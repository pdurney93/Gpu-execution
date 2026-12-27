// SPDX-License-Identifier: AGPL-3.0-only
//! Generate a serial reference loop and an equivalent checked CubeCL launch.
#![forbid(unsafe_code)]
mod striped;
use proc_macro::TokenStream;
use proc_macro2::TokenStream as Tokens;
use quote::{format_ident, quote};
use syn::{parse_macro_input, Error, FnArg, ItemFn, Pat, Type};

#[proc_macro_attribute]
pub fn kernel(attr: TokenStream, input: TokenStream) -> TokenStream {
    let option = attr.to_string();
    let exact = match option.as_str() {
        "" | "single" | "ordered" => false,
        "exact" => true,
        _ => {
            return Error::new(
                proc_macro2::Span::call_site(),
                "expected #[kernel] or #[kernel(exact)]",
            )
            .to_compile_error()
            .into()
        }
    };
    expand(
        parse_macro_input!(input as ItemFn),
        exact,
        option == "single",
        option == "ordered",
    )
    .unwrap_or_else(Error::into_compile_error)
    .into()
}

fn uses_type(tokens: Tokens, scalar: &str) -> bool {
    for token in tokens {
        match token {
            proc_macro2::TokenTree::Ident(i) if i == scalar => return true,
            proc_macro2::TokenTree::Literal(l) if l.to_string().ends_with(scalar) => return true,
            proc_macro2::TokenTree::Group(g) if uses_type(g.stream(), scalar) => return true,
            _ => {}
        }
    }
    false
}
fn is_family(attr: &syn::Attribute) -> bool {
    attr.path().is_ident("launch_family")
}

#[derive(Default)]
struct Hints {
    sparse: bool,
    indexed: bool,
    irregular: bool,
}
impl Hints {
    fn record(&mut self, attr: &syn::Attribute) {
        let Some(ident) = attr.path().get_ident() else {
            return;
        };
        match ident.to_string().as_str() {
            "segmented" | "csr_values" | "csr_offsets" | "row_map" | "offset_table" => {
                self.sparse = true
            }
            "gather" | "scatter" | "link_bounds" | "record_bounds" | "optional_lookup" => {
                self.indexed = true
            }
            "oriented_records" | "sweep" | "flat_records" | "table" | "row_bounds" => {
                self.irregular = true
            }
            _ => {}
        }
    }
}
fn is_reduction_channel(attr: &syn::Attribute) -> bool {
    attr.path().is_ident("reduction_channel")
}
fn is_group_column(attr: &syn::Attribute) -> bool {
    attr.path().is_ident("group_columns")
}
fn is_empty_argument(attr: &syn::Attribute) -> bool {
    attr.path().is_ident("empty")
}
fn is_loop_input(a: &&syn::Attribute) -> bool {
    a.path().is_ident("loop_input")
}
fn is_shaped(a: &&syn::Attribute) -> bool {
    a.path().is_ident("independent")
        || a.path().is_ident("covers")
        || a.path().is_ident("cover_bounds")
}
struct Segments {
    offsets: syn::Ident,
    rows: syn::Ident,
}
impl syn::parse::Parse for Segments {
    fn parse(s: syn::parse::ParseStream<'_>) -> syn::Result<Self> {
        let offsets = s.parse()?;
        s.parse::<syn::Token![,]>()?;
        let rows = s.parse()?;
        Ok(Self { offsets, rows })
    }
}
struct Axis {
    buffer: syn::Ident,
    rank: usize,
    index: usize,
}
impl syn::parse::Parse for Axis {
    fn parse(s: syn::parse::ParseStream<'_>) -> syn::Result<Self> {
        let buffer = s.parse()?;
        s.parse::<syn::Token![,]>()?;
        let rank = s.parse::<syn::LitInt>()?.base10_parse()?;
        s.parse::<syn::Token![,]>()?;
        let index = s.parse::<syn::LitInt>()?.base10_parse()?;
        if !(1..=3).contains(&rank) {
            return Err(s.error("invalid axis"));
        }
        Ok(Self {
            buffer,
            rank,
            index,
        })
    }
}
fn expand(mut f: ItemFn, exact: bool, single: bool, ordered: bool) -> syn::Result<Tokens> {
    let mut family = None;
    if let Some(index) = f.attrs.iter().position(is_family) {
        family = Some(f.attrs.remove(index).parse_args::<syn::Ident>()?);
    }
    let source = quote!(#f).to_string();
    let mut kernel_id = 0xcbf29ce484222325u64;
    for byte in source.bytes() {
        kernel_id = (kernel_id ^ u64::from(byte)).wrapping_mul(0x100000001b3);
    }
    let float = uses_type(quote!(#f), "f32");
    let mut hints = Hints::default();
    let double = uses_type(quote!(#f), "f64");
    let wide_integer = uses_type(quote!(#f), "i64");
    let wide_unsigned = uses_type(quote!(#f), "u64");
    let signed_short = uses_type(quote!(#f), "i16");
    let short = uses_type(quote!(#f), "u16");
    let byte = uses_type(quote!(#f), "u8");
    let mut bindings = 0usize;
    let ItemFn {
        attrs,
        vis,
        sig,
        block,
    } = f;
    if !sig.generics.params.is_empty()
        || sig.asyncness.is_some()
        || sig.unsafety.is_some()
        || sig.abi.is_some()
        || sig.constness.is_some()
        || sig.variadic.is_some()
        || !matches!(sig.output, syn::ReturnType::Default)
    {
        return Err(Error::new_spanned(
            sig,
            "kernels must be plain functions returning ()",
        ));
    }
    let dots = if exact {
        striped::Plan::recognize(&sig, &block)
    } else {
        None
    };
    let name = sig.ident;
    let mut indices = vec![];
    let mut params = vec![];
    let mut args_init = vec![];
    let mut args = vec![];
    let mut host = vec![];
    let mut host_scalars = vec![];
    let mut host_slices = vec![];
    let mut point = None;
    let mut cpu_batch = None;
    let mut tile_width = None;
    let mut partial_tile = false;
    let mut grouping = None;
    let mut map_reduce = false;
    let mut group_columns = false;
    let mut fold = None;
    let mut gpu = vec![];
    let mut checks = vec![];
    let mut output_checks = vec![];
    let mut invalidate = vec![];
    let mut output = false;
    for param in sig.inputs {
        let FnArg::Typed(p) = param else {
            return Err(Error::new_spanned(param, "unexpected receiver"));
        };
        let Pat::Ident(id) = *p.pat else {
            return Err(Error::new_spanned(p.pat, "use a simple identifier"));
        };
        let ident = id.ident;
        if ident.to_string().starts_with("__gpu_") {
            return Err(Error::new_spanned(ident, "reserved kernel argument prefix"));
        }
        for attr in &p.attrs {
            hints.record(attr);
        }
        let ty = p.ty;
        if params.is_empty() && matches!(&*ty, Type::Path(t) if t.path.is_ident("usize")) {
            indices.push(ident);
            continue;
        }
        params.push(quote!(#ident: #ty));
        let local = format_ident!("__gpu_host_{}", host.len());
        host.push(local.clone());
        let scalar = if let Type::Reference(reference) = &*ty {
            let Type::Slice(slice) = &*reference.elem else {
                return Err(Error::new_spanned(ty, "expected a slice"));
            };
            let scalar = &slice.elem;
            bindings += 1;
            let mutability = reference.mutability;
            // Injectivity implies a valid gather too. Validate writers
            // before readers so they can share one cold map readback.
            let checks = if mutability.is_some() {
                &mut output_checks
            } else {
                &mut checks
            };
            args.push(quote!(#ident: & #mutability ::gpu_execution::Buffer<#scalar>));
            let mut packed = None;
            let mut segments = None;
            let mut ordered_target = None;
            let mut group_output = false;
            let mut leader = None;
            let mut partition = None;
            let mut bands = None;
            let mut partials = None;
            let mut lookup = None;
            let mut serial_array = None;
            let mut record_grid = false;
            let mut optional = false;
            let mut checked_volume = false;
            let mut condition = None;
            let mut vector = None;
            let mut full_grid = false;
            let mut mapped = None;
            let mut second_block = None;
            let mut table = None;
            let mut origin = None;
            let mut columns = None;
            let mut row_checks = Vec::new();
            for attr in &p.attrs {
                if attr.path().is_ident("group_rows") {
                    let spec = attr.parse_args_with(
                        syn::punctuated::Punctuated::<syn::Expr, syn::Token![,]>::parse_terminated,
                    )?;
                    if spec.len() != 4 || grouping.is_some() || mutability.is_none() {
                        return Err(Error::new_spanned(
                            attr,
                            "expected one primary grouped destination",
                        ));
                    }
                    let (keys, selector, signed) = (&spec[0], &spec[1], &spec[2]);
                    let check = match &spec[3] {
                        syn::Expr::Lit(syn::ExprLit {
                            lit: syn::Lit::Bool(b),
                            ..
                        }) if b.value => quote!(__gpu_rows.check_increments(#ident)?;),
                        syn::Expr::Lit(syn::ExprLit {
                            lit: syn::Lit::Bool(_),
                            ..
                        }) => quote!(),
                        _ => {
                            return Err(Error::new_spanned(
                                attr,
                                "expected a literal increment check",
                            ))
                        }
                    };
                    checks.push(quote! {
                        #ident.check(__gpu_device,0,false,stringify!(#ident))?;
                        #ident.dimensions(1,&__gpu_shape)?;
                    });
                    grouping = Some(quote! {
                        let __gpu_rows=#keys.grouped_rows(#selector,__gpu_n,#ident.len(),#signed)?;
                        if __gpu_rows.active()==0 {
                            ::gpu_execution::checked::skipped_launch("all_rows_masked");
                            return Ok(());
                        }
                        #check
                    });
                    group_output = true;
                }
                if is_group_column(attr) {
                    group_columns = true;
                    let Segments {
                        offsets: primary,
                        rows: reference,
                    } = attr.parse_args()?;
                    if mutability.is_none() {
                        return Err(Error::new_spanned(attr, "expected a mutable group table"));
                    }
                    checks.push(quote!{
                        #ident.check(__gpu_device,0,false,stringify!(#ident))?;
                        {
                            let shape=#ident.dimensions(2,&__gpu_shape)?;
                            let width=#reference.dimensions(2,&__gpu_shape)?[1];
                            if shape[0]<#primary.len() || shape[1]<width/2{return Err("insufficient grouped table extent".into());}
                        }
                    });
                    group_output = true;
                }
                if attr.path().is_ident("gather") || attr.path().is_ident("scatter") {
                    packed = Some(attr.parse_args::<syn::Ident>()?);
                }
                if attr.path().is_ident("segmented") {
                    segments = Some(attr.parse_args::<Segments>()?);
                }
                if attr.path().is_ident("independent_rows") {
                    let pair = attr.parse_args_with(
                        syn::punctuated::Punctuated::<syn::Ident, syn::Token![,]>::parse_terminated,
                    )?;
                    if pair.len() != 2 || mutability.is_none() {
                        return Err(Error::new_spanned(
                            attr,
                            "expected row IDs and an adjacency table for a writable field",
                        ));
                    }
                    let (ids, adj) = (&pair[0], &pair[1]);
                    checks.push(
                        quote!(#ids.validate_independent(__gpu_device,__gpu_n,#ident.len(),#adj)?;),
                    );
                }
                if attr.path().is_ident("csr_offsets") {
                    let active = attr.parse_args::<syn::Expr>()?;
                    checks.push(quote! {
                        if #active {
                            #ident.check(__gpu_device,__gpu_n+1,false,stringify!(#ident))?;
                        }
                    });
                }
                if attr.path().is_ident("csr_values") {
                    let parts = attr.parse_args_with(
                        syn::punctuated::Punctuated::<syn::Expr, syn::Token![,]>::parse_terminated,
                    )?;
                    if parts.len() != 2 || mutability.is_some() {
                        return Err(Error::new_spanned(
                            attr,
                            "expected offsets and a uniform test on a read-only input",
                        ));
                    }
                    let (offsets, active) = (&parts[0], &parts[1]);
                    checks.push(quote! {
                        if #active {
                            #offsets.validate_indices(__gpu_device,__gpu_n+1,#ident.len()+1,false)?;
                        }
                    });
                }
                if attr.path().is_ident("flat_records") {
                    let parts = attr.parse_args_with(
                        syn::punctuated::Punctuated::<syn::Expr, syn::Token![,]>::parse_terminated,
                    )?;
                    if parts.len() != 3 || mutability.is_some() || indices.len() != 2 {
                        return Err(Error::new_spanned(
                            attr,
                            "expected stride, record width and guard on a read-only 2D launch",
                        ));
                    }
                    let (stride, lanes, active) = (&parts[0], &parts[1], &parts[2]);
                    checks.push(quote! {
                        if __gpu_n != 0 && (#active) {
                            let stride=usize::try_from(#stride).map_err(|_|"negative record stride")?;
                            let required=(__gpu_shape[0]-1).checked_mul(stride)
                                .and_then(|last|last.checked_add(__gpu_shape[1]))
                                .and_then(|records|records.checked_mul(#lanes))
                                .ok_or("record extent overflow")?;
                            if required > i32::MAX as usize || required > #ident.len() {
                                return Err("flattened record grid exceeds input or int32 indexing".into());
                            }
                        }
                    });
                }
                if attr.path().is_ident("checked_width") {
                    let parts = attr.parse_args_with(
                        syn::punctuated::Punctuated::<syn::Expr, syn::Token![,]>::parse_terminated,
                    )?;
                    let required = match parts.len() {
                        1 => quote!(true),
                        3 => {
                            let (source, width) = (&parts[1], &parts[2]);
                            quote!(#source.dimensions(2,&__gpu_shape)?[1]==#width)
                        }
                        _ => {
                            return Err(Error::new_spanned(
                                attr,
                                "expected a column count and optional width guard",
                            ))
                        }
                    };
                    let n = &parts[0];
                    checks.push(quote! {
                        if #required && #ident.dimensions(2,&__gpu_shape)?[1]<#n {
                            return Err("mapped table has too few columns".into());
                        }
                    });
                }
                if attr.path().is_ident("optional_lookup") {
                    let parts = attr.parse_args_with(
                        syn::punctuated::Punctuated::<syn::Expr, syn::Token![,]>::parse_terminated,
                    )?;
                    if parts.len() != 3 || mutability.is_some() || indices.len() != 1 {
                        return Err(Error::new_spanned(
                            attr,
                            "expected an optional signed lookup, width and guard",
                        ));
                    }
                    lookup = Some(parts);
                }
                if attr.path().is_ident("partials") {
                    let plan = attr.parse_args::<Axis>()?;
                    if mutability.is_some() || !(1..=2).contains(&plan.rank) || plan.index == 0 {
                        return Err(Error::new_spanned(attr, "invalid partial table"));
                    }
                    partials = Some(plan);
                }
                if attr.path().is_ident("bands") {
                    let parts = attr.parse_args_with(
                        syn::punctuated::Punctuated::<syn::Expr, syn::Token![,]>::parse_terminated,
                    )?;
                    if parts.len() != 3 || indices.len() != 1 {
                        return Err(Error::new_spanned(
                            attr,
                            "expected a band table, side and direct flag",
                        ));
                    }
                    bands = Some(parts);
                }
                if attr.path().is_ident("lane_limit") {
                    if mutability.is_some() {
                        return Err(Error::new_spanned(
                            attr,
                            "component selectors must be immutable",
                        ));
                    }
                    let limit = attr.parse_args::<syn::LitInt>()?.base10_parse::<usize>()?;
                    checks.push(quote! {#ident.validate_lanes(__gpu_device,#limit)?;});
                }
                if attr.path().is_ident("oriented_records") {
                    let parts = attr.parse_args_with(
                        syn::punctuated::Punctuated::<syn::Expr, syn::Token![,]>::parse_terminated,
                    )?;
                    if parts.len() != 2 || mutability.is_some() {
                        return Err(Error::new_spanned(
                            attr,
                            "expected an immutable index table and record width",
                        ));
                    }
                    let (map, width) = (&parts[0], &parts[1]);
                    checks.push(quote!{
                        if #width==0 || !#ident.len().is_multiple_of(#width){return Err("incomplete oriented record".into());}
                        #map.validate_magnitudes(__gpu_device,#ident.len()/#width)?;
                    });
                }
                if attr.path().is_ident("selected_lines") {
                    let parts = attr.parse_args_with(
                        syn::punctuated::Punctuated::<syn::Ident, syn::Token![,]>::parse_terminated,
                    )?;
                    if parts.len() != 2 || mutability.is_some() || indices.len() != 1 {
                        return Err(Error::new_spanned(
                            attr,
                            "a line selection needs an immutable map and two dimensions",
                        ));
                    }
                    let (stride, height) = (&parts[0], &parts[1]);
                    checks.push(quote! {{
                        if #stride<=0 || #height<=0 || #stride.checked_mul(#height).is_none() {
                            return Err("invalid selected line shape".into());
                        }
                        #ident.validate_indices(__gpu_device,__gpu_n,#stride as usize,true)?;
                    }});
                }
                if attr.path().is_ident("line_links") {
                    let parts = attr.parse_args_with(
                        syn::punctuated::Punctuated::<syn::Ident, syn::Token![,]>::parse_terminated,
                    )?;
                    if parts.len() != 3 || indices.len() != 1 {
                        return Err(Error::new_spanned(
                            attr,
                            "expected selected columns, neighbour IDs and stride",
                        ));
                    }
                    let (map, adj, stride) = (&parts[0], &parts[1], &parts[2]);
                    checks.push(quote! {
                        #map.validate_line_links(__gpu_device,__gpu_n,#stride as usize,#adj,true)?;
                    });
                }
                if attr.path().is_ident("volume") {
                    checked_volume = true;
                    let parts = attr.parse_args_with(
                        syn::punctuated::Punctuated::<syn::Ident, syn::Token![,]>::parse_terminated,
                    )?;
                    if indices.len() != 1 || parts.len() != 3 || mutability.is_some() {
                        return Err(Error::new_spanned(
                            attr,
                            "expected three immutable extents for a volume input",
                        ));
                    }
                    let (z, y, x) = (&parts[0], &parts[1], &parts[2]);
                    checks.push(quote!{{
                        let shape=#ident.dimensions(3,&__gpu_shape)?;
                        let n=shape[0].checked_mul(shape[1]).ok_or("volume size overflow")?;
                        if #z<=0 || #y<=0 || #x<=0 || shape[0]!=#z as usize
                            || shape[1]!=#y as usize || shape[2]!=#x as usize
                            || n.checked_mul(shape[2])!=Some(#ident.len())
                            || #ident.len()>i32::MAX as usize {
                            return Err(concat!("invalid flattened volume for ",stringify!(#ident)).into());
                        }
                    }});
                }
                if attr.path().is_ident("mapped_layers") {
                    checked_volume = true;
                    let parts = attr.parse_args_with(
                        syn::punctuated::Punctuated::<syn::Ident, syn::Token![,]>::parse_terminated,
                    )?;
                    if indices.len() != 1
                        || !(2..=3).contains(&parts.len())
                        || (parts.len() == 3 && mutability.is_some())
                    {
                        return Err(Error::new_spanned(
                            attr,
                            "expected a primary map, stride and optional read-only second map",
                        ));
                    }
                    let (ids, stride) = (&parts[0], &parts[1]);
                    let proof = if parts.len() == 3 {
                        let gather = &parts[2];
                        quote! {
                            #ids.validate_indices(__gpu_device,count,#gather.len(),false)?;
                            #gather.validate_indices(__gpu_device,#gather.len(),width,false)?;
                        }
                    } else {
                        let unique = mutability.is_some();
                        quote!(#ids.validate_indices(__gpu_device,count,width,#unique)?;)
                    };
                    checks.push(quote!{{
                        let count=#ids.len();
                        if count==0 || count>i32::MAX as usize || #stride<=0 {return Err("expected nonempty row map and positive layer stride".into());}
                        let width=#stride as usize;
                        let total=__gpu_n.div_ceil(count).checked_mul(width).ok_or("layer size overflow")?;
                        if total>i32::MAX as usize || total>#ident.len(){return Err("mapped layers exceed 32-bit addressing or storage".into());}
                        #ident.dimensions(1,&__gpu_shape)?;
                        #proof
                    }});
                }
                if attr.path().is_ident("column_grid") {
                    checked_volume = true;
                    let parts = attr.parse_args_with(
                        syn::punctuated::Punctuated::<syn::Ident, syn::Token![,]>::parse_terminated,
                    )?;
                    if indices.len() != 1 || !(2..=3).contains(&parts.len()) {
                        return Err(Error::new_spanned(
                            attr,
                            "expected one worker axis and immutable grid extents",
                        ));
                    }
                    let (depth, width) = (&parts[0], &parts[1]);
                    let rows = if parts.len() == 3 {
                        let height = &parts[2];
                        quote!(#height>0 && shape[1]==#height as usize)
                    } else {
                        quote!(true)
                    };
                    checks.push(quote!{{
                        let shape=#ident.dimensions(3,&__gpu_shape)?;
                        if #depth<=0 || #width<=0 || !(#rows) || shape[0]!=#depth as usize
                            || shape[2]!=#width as usize || shape[1].checked_mul(shape[2])!=Some(__gpu_n)
                            || __gpu_n.checked_mul(shape[0])!=Some(#ident.len()) || #ident.len()>i32::MAX as usize {
                            return Err(concat!("invalid layer, column or launch extent for ",stringify!(#ident)).into());
                        }
                    }});
                }
                if attr.path().is_ident("sweep") {
                    let parts = attr.parse_args_with(
                        syn::punctuated::Punctuated::<syn::Expr, syn::Token![,]>::parse_terminated,
                    )?;
                    if parts.len() != 4 || indices.len() != 1 {
                        return Err(Error::new_spanned(
                            attr,
                            "a one-dimensional sweep requires stride, height, width and rank",
                        ));
                    }
                    let (stride, height, width, rank) =
                        (&parts[0], &parts[1], &parts[2], &parts[3]);
                    checks.push(quote!{{
                        if #stride<=0 || #height<=0 || __gpu_n > #stride as usize {
                            return Err("invalid line launch or extent".into());
                        }
                        let rows=(#stride as usize).checked_mul(#height as usize).ok_or("line shape overflow")?;
                        let lanes = if #rank==2 {
                            let dims=#ident.dimensions(2,&__gpu_shape)?;
                            if dims[1]<#width {return Err("incomplete row of a line table".into());}
                            dims[1]
                        } else { #width };
                        let elements=rows.checked_mul(lanes).ok_or("line size overflow")?;
                        if elements>i32::MAX as usize || #ident.len()<elements {
                            return Err("line size exceeds buffer or int32 index range".into());
                        }
                    }});
                }
                if attr.path().is_ident("record_bounds") {
                    let parts = attr.parse_args_with(
                        syn::punctuated::Punctuated::<syn::Expr, syn::Token![,]>::parse_terminated,
                    )?;
                    if parts.len() != 3 || mutability.is_some() {
                        return Err(Error::new_spanned(
                            attr,
                            "expected read-only indexed records",
                        ));
                    }
                    let (map, width, signed) = (&parts[0], &parts[1], &parts[2]);
                    checks.push(quote!{
                        if #width==0 || !#ident.len().is_multiple_of(#width){return Err("incomplete record".into());}
                        #map.validate_selection(__gpu_device,__gpu_n,#ident.len()/#width,#signed)?;
                    });
                }
                if attr.path().is_ident("row_bounds") || attr.path().is_ident("link_bounds") {
                    let parts = attr.parse_args_with(
                        syn::punctuated::Punctuated::<syn::Expr, syn::Token![,]>::parse_terminated,
                    )?;
                    let linked = attr.path().is_ident("link_bounds");
                    if parts.len() != 2 + usize::from(linked) && !(linked && parts.len() == 4) {
                        return Err(Error::new_spanned(attr, "invalid row check"));
                    }
                    let map = &parts[0];
                    let rank = &parts[1];
                    let limit = quote!(#ident.dimensions(#rank,&__gpu_shape)?[0]);
                    if linked {
                        let signed = &parts[2];
                        let active = match parts.get(3) {
                            Some(test) => quote!(#test),
                            None => quote!(true),
                        };
                        checks.push(quote! {
                            if #active {
                                #map.validate_links(__gpu_device,#limit,#signed)?;
                            }
                        });
                    } else {
                        checks.push(
                            quote!(#map.validate_indices(__gpu_device,__gpu_n,#limit,false)?;),
                        );
                    }
                }
                if attr.path().is_ident("partition") {
                    let values = attr.parse_args_with(
                        syn::punctuated::Punctuated::<syn::Expr, syn::Token![,]>::parse_terminated,
                    )?;
                    if values.len() != 4 || indices.len() != 1 {
                        return Err(Error::new_spanned(attr,"a one-dimensional partition needs a reference, span, width and optional flag"));
                    }
                    partition = Some(values);
                }
                if attr.path().is_ident("leader") {
                    leader = Some(attr.parse_args::<syn::Expr>()?);
                }
                if attr.path().is_ident("worker_limit") {
                    let limit = attr.parse_args::<syn::LitInt>()?.base10_parse::<usize>()?;
                    checks.push(quote!{if __gpu_n>#limit {return Err("launch exceeds proven worker domain".into());}});
                }
                if attr.path().is_ident("offset_span") {
                    let base = attr.parse_args::<syn::LitInt>()?.base10_parse::<usize>()?;
                    checks.push(quote!{{
                        let end=__gpu_n.checked_add(#base).ok_or("output span overflow")?;
                        if end>i32::MAX as usize || end>#ident.len() {return Err("output span exceeds storage or 32-bit addressing".into());}
                    }});
                }
                if attr.path().is_ident("minimum") {
                    let n = attr.parse_args::<syn::LitInt>()?.base10_parse::<usize>()?;
                    checks.push(quote!(#ident.check(__gpu_device,#n,false,stringify!(#ident))?;));
                }
                if attr.path().is_ident("positive_axis") {
                    let values=attr.parse_args_with(syn::punctuated::Punctuated::<syn::LitInt,syn::Token![,]>::parse_terminated)?;
                    if values.len() != 2 {
                        return Err(Error::new_spanned(attr, "expected rank and axis"));
                    }
                    let rank = values[0].base10_parse::<usize>()?;
                    let axis = values[1].base10_parse::<usize>()?;
                    if axis >= rank {
                        return Err(Error::new_spanned(attr, "invalid step axis"));
                    }
                    checks.push(quote!{if #ident.dimensions(#rank,&__gpu_shape)?[#axis]==0{return Err("loop stride must be positive".into());}});
                }
                if attr.path().is_ident("record_grid") || attr.path().is_ident("record_input") {
                    let args = attr.parse_args_with(
                        syn::punctuated::Punctuated::<syn::Expr, syn::Token![,]>::parse_terminated,
                    )?;
                    let parts: Vec<_> = args.iter().collect();
                    let Some((width, axes)) = parts.split_first() else {
                        return Err(Error::new_spanned(attr, "expected record width and axes"));
                    };
                    if !(2..=3).contains(&axes.len()) {
                        return Err(Error::new_spanned(
                            attr,
                            "expected two or three record axes",
                        ));
                    }
                    if attr.path().is_ident("record_grid") {
                        record_grid = true;
                    } else if mutability.is_some() {
                        return Err(Error::new_spanned(
                            attr,
                            "extra input extents require immutable storage",
                        ));
                    }
                    checks.push(quote! {
                        #ident.check(__gpu_device,0,false,stringify!(#ident))?;
                        #ident.check_records(#width,&[#(#axes),*])?;
                    });
                }
                if attr.path().is_ident("serial_array") {
                    let values = attr.parse_args_with(syn::punctuated::Punctuated::<syn::LitInt,syn::Token![,]>::parse_terminated)?;
                    if !single || values.len() != 2 {
                        return Err(Error::new_spanned(
                            attr,
                            "expected rank and width in a single-invocation kernel",
                        ));
                    }
                    let rank = values[0].base10_parse::<usize>()?;
                    let width = values[1].base10_parse::<usize>()?;
                    if !(1..=3).contains(&rank) || !(1..=4).contains(&width) {
                        return Err(Error::new_spanned(attr, "invalid serial array layout"));
                    }
                    serial_array = Some((rank, width));
                }
                if attr.path().is_ident("ordered_target") {
                    let rank = if matches!(attr.meta, syn::Meta::Path(_)) {
                        1
                    } else {
                        attr.parse_args::<syn::LitInt>()?.base10_parse::<usize>()?
                    };
                    ordered_target = Some(rank);
                }
                optional |= attr.path().is_ident("optional");
                if attr.path().is_ident("required_if") {
                    condition = Some(attr.parse_args::<syn::Expr>()?);
                }
                full_grid |= attr.path().is_ident("full_grid");
                if attr.path().is_ident("vectors") || attr.path().is_ident("vector_input") {
                    let width = attr.parse_args::<syn::LitInt>()?.base10_parse::<usize>()?;
                    if !(2..=4).contains(&width) {
                        return Err(Error::new_spanned(attr, "invalid vector width"));
                    }
                    vector = Some((width, attr.path().is_ident("vectors")));
                }
                if attr.path().is_ident("second_block") {
                    second_block = Some(attr.parse_args::<Axis>()?);
                }
                if attr.path().is_ident("row_map") {
                    mapped = Some(attr.parse_args::<Axis>()?);
                }
                if attr.path().is_ident("columns") {
                    columns = Some(attr.parse_args::<syn::LitInt>()?.base10_parse::<usize>()?);
                }
                if attr.path().is_ident("optional_row") || attr.path().is_ident("required_row") {
                    let row = attr.parse_args::<syn::Ident>()?;
                    let required = attr.path().is_ident("required_row");
                    row_checks.push(quote!{
                        if #row<0{
                            if #required{return Err("negative row selector".into());}
                        }else{
                            if (#row as usize)>=shape[0] || shape[1]<__gpu_n{return Err("selected table row is out of bounds".into());}
                        }
                    });
                }
                if attr.path().is_ident("offset_table") {
                    let Axis {
                        buffer,
                        rank,
                        index,
                    } = attr.parse_args::<Axis>()?;
                    if rank != 2 {
                        return Err(Error::new_spanned(attr, "offset table must have rank two"));
                    }
                    origin = Some(buffer);
                    table = Some(index);
                }
                if attr.path().is_ident("table") {
                    table = Some(attr.parse_args::<syn::LitInt>()?.base10_parse::<usize>()?);
                }
            }
            if p.attrs.iter().any(is_reduction_channel) {
                if mutability.is_none() {
                    return Err(Error::new_spanned(
                        ty,
                        "reduction partials must be writable",
                    ));
                }
                map_reduce = true;
                checks.push(quote!(#ident.check(__gpu_device,__gpu_n.div_ceil(32),true,stringify!(#ident))?;));
            } else if group_output {
                // Primary and column extents were checked with their group attributes.
            } else if let Some(Segments { offsets, rows }) = segments {
                let unique = mutability.is_some();
                let enabled = match condition {
                    Some(predicate) => quote!(#predicate),
                    None => quote!(true),
                };
                checks.push(quote! {
                    #ident.check(__gpu_device,0,false,stringify!(#ident))?;
                    if #enabled {
                        let entries=#offsets.segment_end(__gpu_device,__gpu_n)?;
                        #rows.validate_indices(__gpu_device,entries,#ident.len(),#unique)?;
                    }
                });
            } else if p.attrs.iter().any(is_empty_argument) {
                checks.push(quote! {#ident.check(__gpu_device,0,true,stringify!(#ident))?;});
            } else if let Some(parts) = lookup {
                let (map, width, guarded) = (&parts[0], &parts[1], &parts[2]);
                checks.push(quote!{
                    #ident.check(__gpu_device,0,false,stringify!(#ident))?;
                    if !#ident.len().is_multiple_of(#width) {return Err("invalid lookup vector length".into());}
                    if !#guarded || !#ident.is_empty(){
                        let count=#ident.len()/#width;
                        if #map.is_empty(){
                            if count<__gpu_n{return Err("short dense lookup".into());}
                        }else{
                            #map.check(__gpu_device,__gpu_n,false,stringify!(#map))?;
                            #map.validate_links(__gpu_device,count,true)?;
                        }
                    }
                });
            } else if let Some(Axis {
                buffer: count,
                rank,
                index: width,
            }) = partials
            {
                checks.push(quote!{
                    #ident.check(__gpu_device,0,false,stringify!(#ident))?;
                    {
                        let dims=#ident.dimensions(#rank,&__gpu_shape)?;
                        if #count<0 || dims[0]<#count as usize || (#rank==2 && dims[1]<__gpu_n/#width){
                            return Err("invalid partial table extent".into());
                        }
                    }
                });
            } else if let Some(parts) = bands {
                let (reference, upper, direct) = (&parts[0], &parts[1], &parts[2]);
                checks.push(quote! {
                    {
                        #ident.check(__gpu_device,0,false,stringify!(#ident))?;
                        let shape=#ident.dimensions(2,&__gpu_shape)?;
                        let width=#reference.dimensions(2,&__gpu_shape)?[1];
                        if (#direct && shape[0]<__gpu_n) || shape[1]<(width/2)*(1+usize::from(#upper)){
                            return Err(concat!("invalid table bands for ",stringify!(#ident)).into());
                        }
                    }
                });
            } else if let Some(region) = partition {
                let (reference, span, lanes, optional) =
                    (&region[0], &region[1], &region[2], &region[3]);
                checks.push(quote!{
                    {
                        let stride=#lanes;
                        if #span<=0 || stride<=0 {return Err("partition span and stride must be positive".into());}
                        let groups=__gpu_logical_shape[0].div_ceil(stride as usize);
                        let last_base=(groups as u64-1)*#span as u64;
                        if last_base+(#span).max(stride-1) as u64>i32::MAX as u64 {
                            return Err("partition index overflow".into());
                        }
                        let count=if #optional && #ident.is_empty(){0}else{#reference.len()};
                        #ident.check(__gpu_device,count,false,stringify!(#ident))?;
                        #ident.dimensions(1,&__gpu_shape)?;
                    }
                });
            } else if let Some(slot) = leader {
                if mutability.is_none() || indices.len() != 1 {
                    return Err(Error::new_spanned(
                        ty,
                        "expected a mutable thread-zero slot in a 1D kernel",
                    ));
                }
                checks.push(quote! {
                    #ident.check(__gpu_device,0,false,stringify!(#ident))?;
                    #ident.dimensions(1,&__gpu_shape)?;
                    if (#slot as usize)>=#ident.len(){
                        return Err(concat!("thread-zero slot out of bounds for ",stringify!(#ident)).into());
                    }
                });
            } else if record_grid {
                // Each access has its own extent check above.
            } else if let Some((rank, width)) = serial_array {
                checks.push(quote! {
                    #ident.check(__gpu_device,0,false,stringify!(#ident))?;
                    #ident.check_records(#width,&[0usize;#rank])?;
                });
            } else if let Some(rank) = ordered_target {
                if !ordered || mutability.is_none() {
                    return Err(Error::new_spanned(
                        ty,
                        "ordered destination requires an ordered kernel",
                    ));
                }
                checks.push(quote! {
                    #ident.check(__gpu_device,0,false,stringify!(#ident))?;
                    #ident.dimensions(#rank,&__gpu_shape)?;
                });
            } else if full_grid {
                checks.push(quote! {
                    #ident.check(__gpu_device,__gpu_n,true,stringify!(#ident))?;
                    if #ident.dimensions(__gpu_shape.len(),&__gpu_shape)?!=__gpu_shape {
                        return Err("row-major indexing requires the exact launch grid".into());
                    }
                });
            } else if let Some((width, direct)) = vector {
                if optional && mutability.is_some() {
                    return Err(Error::new_spanned(ty, "optional vectors must be read-only"));
                }
                checks.push(quote!{
                    #ident.check(__gpu_device,0,false,stringify!(#ident))?;
                    let required = #direct && !(#optional && #ident.is_empty());
                    if !#ident.len().is_multiple_of(#width) || (required && #ident.len()/#width<__gpu_n){
                        return Err("invalid vector array length".into());
                    }
                });
                if let Some(Axis {
                    buffer,
                    rank: 1,
                    index: 1,
                }) = mapped
                {
                    let unique = mutability.is_some();
                    let limit = if let Some(Axis {
                        buffer: reference,
                        rank: lanes,
                        index: 2,
                    }) = second_block
                    {
                        if lanes == 0 {
                            return Err(Error::new_spanned(ty, "expected positive vector width"));
                        }
                        quote! {{
                            let cells=#reference.len()/#lanes;
                            let stored=#ident.len()/#width;
                            if stored!=cells && stored!=cells*2 {return Err("expected one or two complete blocks".into());}
                            cells
                        }}
                    } else if second_block.is_some() {
                        return Err(Error::new_spanned(ty, "expected a second block"));
                    } else {
                        quote!(#ident.len()/#width)
                    };
                    checks.push(quote! {{
                        let extent=#limit;
                        if #buffer.is_empty(){
                            if extent<__gpu_n{return Err("too few vector rows".into());}
                        }else{
                            #buffer.validate_indices(__gpu_device,__gpu_n,extent,#unique)?;
                        }
                    }});
                } else if mapped.is_some() {
                    return Err(Error::new_spanned(
                        ty,
                        "expected a one-dimensional vector row map",
                    ));
                } else if let Some(rows) = packed {
                    let unique = mutability.is_some();
                    checks.push(quote! {
                        #rows.validate_indices(__gpu_device,__gpu_n,#ident.len()/#width,#unique)?;
                    });
                }
            } else if let Some(Axis {
                buffer,
                rank,
                index,
            }) = mapped
            {
                let unique = mutability.is_some();
                let mut required = quote!(true);
                if let Some(test) = condition {
                    if unique {
                        return Err(Error::new_spanned(
                            ty,
                            "conditional row inputs must be read-only",
                        ));
                    }
                    required = quote!(#test);
                }
                checks.push(quote!{
                    #ident.check(__gpu_device,0,false,stringify!(#ident))?;
                    if (#required) && !(#optional && #ident.is_empty()) {
                        let shape=#ident.dimensions(#rank,&__gpu_shape)?;
                        if shape.len()==2 && shape[1]<#index{return Err("row table is too narrow".into());}
                        if #buffer.is_empty() {
                            if shape[0]<__gpu_n{return Err(concat!("too few dense rows for ",stringify!(#ident)).into());}
                        }else{
                            #buffer.validate_indices(__gpu_device,__gpu_n,shape[0],#unique)?;
                        }
                    }
                });
            } else if let Some(height) = columns {
                checks.push(quote!{
                    #ident.check(__gpu_device,0,false,stringify!(#ident))?;
                    {
                        let shape=#ident.dimensions(2,&__gpu_shape)?;
                        if #height>0 && (shape[0]<#height || shape[1]<__gpu_n){return Err("insufficient columns or rows".into());}
                        #(#row_checks)*
                    }
                });
            } else if let Some(width) = table {
                if optional && (mutability.is_some() || origin.is_some()) {
                    return Err(Error::new_spanned(
                        ty,
                        "optional tables must be read-only and unshifted",
                    ));
                }
                let start = if let Some(base) = origin {
                    quote! {usize::try_from(#base).ok().ok_or("negative table row offset")?}
                } else {
                    quote! {0usize}
                };
                checks.push(quote!{
                    #ident.check(__gpu_device,0,false,stringify!(#ident))?;
                    {
                        let shape=#ident.dimensions(2,&__gpu_shape)?;
                        let start=#start;
                        if !(#optional && shape[0]==0) && (start>shape[0] || shape[0]-start<__gpu_n || shape[1]<#width) {
                            return Err(concat!("insufficient table dimensions for ",stringify!(#ident)).into());
                        }
                    }
                });
            } else if let Some(rows) = packed {
                let unique = mutability.is_some();
                checks.push(quote! {
                    #ident.check(__gpu_device,0,false,stringify!(#ident))?;
                    #rows.validate_indices(__gpu_device,__gpu_n,#ident.len(),#unique)?;
                });
            } else if let Some(attr) = p.attrs.iter().find(is_loop_input) {
                let parts = attr.parse_args_with(
                    syn::punctuated::Punctuated::<syn::Expr, syn::Token![,]>::parse_terminated,
                )?;
                if parts.len() != 3 || mutability.is_some() {
                    return Err(Error::new_spanned(
                        attr,
                        "a loop input requires a predicate and two dimensions",
                    ));
                }
                let (active, rows, cols) = (&parts[0], &parts[1], &parts[2]);
                checks.push(quote! {
                    {
                        let rows:i32=#rows;
                        let cols:i32=#cols;
                        if rows<0 || cols<0{return Err("negative loop dimension".into());}
                        let count=rows.checked_mul(cols).ok_or("loop extent exceeds int32")?;
                        let need=if #active {count as usize}else{0usize};
                        #ident.check(__gpu_device,need,false,stringify!(#ident))?;
                        #ident.dimensions(1,&__gpu_shape)?;
                    }
                });
            } else if checked_volume {
                // Full rank, shape and allocation length are checked above.
                checks.push(quote!(#ident.check(__gpu_device,0,false,stringify!(#ident))?;));
            } else if let Some(layout) = p.attrs.iter().find(is_shaped) {
                let (rank, cover_bounds) = if layout.path().is_ident("cover_bounds") {
                    let parts = layout.parse_args_with(
                        syn::punctuated::Punctuated::<syn::Expr, syn::Token![,]>::parse_terminated,
                    )?;
                    let Some(syn::Expr::Lit(first)) = parts.first() else {
                        return Err(Error::new_spanned(layout, "cover_bounds expects rank and bound strings"));
                    };
                    let syn::Lit::Int(rank_lit) = &first.lit else {
                        return Err(Error::new_spanned(layout, "cover_bounds rank must be an integer"));
                    };
                    let rank = rank_lit.base10_parse::<usize>()?;
                    if parts.len() != rank + 1 {
                        return Err(Error::new_spanned(layout, "cover_bounds expects one bound string per axis"));
                    }
                    let mut exprs = Vec::with_capacity(rank);
                    for item in parts.iter().skip(1) {
                        let syn::Expr::Lit(lit) = item else {
                            return Err(Error::new_spanned(item, "cover_bounds bound must be a string literal"));
                        };
                        let syn::Lit::Str(text) = &lit.lit else {
                            return Err(Error::new_spanned(item, "cover_bounds bound must be a string literal"));
                        };
                        exprs.push(syn::parse_str::<syn::Expr>(&text.value())?);
                    }
                    (rank, Some(exprs))
                } else {
                    (
                        layout
                            .parse_args::<syn::LitInt>()?
                            .base10_parse::<usize>()?,
                        None,
                    )
                };
                if mutability.is_some() && layout.path().is_ident("independent") {
                    return Err(Error::new_spanned(
                        layout,
                        "independent buffers must be read-only",
                    ));
                }
                checks.push(quote! {
                    #ident.check(__gpu_device,0,false,stringify!(#ident))?;
                    #ident.dimensions(#rank,&__gpu_shape)?;
                });
                if layout.path().is_ident("covers") {
                    checks.push(quote!(#ident.covers(&__gpu_shape)?;));
                } else if let Some(bound_exprs) = cover_bounds {
                    let axis_checks: Vec<_> = bound_exprs
                        .iter()
                        .enumerate()
                        .map(|(axis, bound)| quote! {
                            if (__gpu_dims[#axis] as i64) < ((__gpu_shape[#axis] as i64).min((#bound) as i64)) {
                                return Err("array is smaller than the launch along an axis".into());
                            }
                        })
                        .collect();
                    checks.push(quote! {{
                        let __gpu_dims = #ident.dimensions(#rank, &__gpu_shape)?;
                        #(#axis_checks)*
                    }});
                }
            } else if let Some(test) = condition {
                // Direct reads and writes share the same lane and extent.
                // The importer requires one uniform guard on every access.
                checks.push(quote! {
                    if #test {
                        #ident.check(__gpu_device,__gpu_n,#exact,stringify!(#ident))?;
                    } else {
                        #ident.check(__gpu_device,0,false,stringify!(#ident))?;
                    }
                });
            } else if optional {
                checks.push(quote!(#ident.check(__gpu_device,if #ident.is_empty(){0}else{__gpu_n},false,stringify!(#ident))?;));
            } else if let Some(span) = p
                .attrs
                .iter()
                .find(|a| a.path().is_ident("span") || a.path().is_ident("range_input"))
            {
                if mutability.is_some() {
                    return Err(Error::new_spanned(ty, "span buffers must be read-only"));
                }
                let count = span.parse_args::<syn::Ident>()?;
                let extent = if span.path().is_ident("range_input") {
                    quote!(#count as usize)
                } else {
                    quote!((#count as usize).max(__gpu_n))
                };
                checks.push(quote! {
                    if #count < 0 {return Err("negative span".into());}
                    #ident.check(__gpu_device, #extent,false,stringify!(#ident))?;
                });
            } else if p.attrs.iter().any(|a| a.path().is_ident("uniform")) {
                if mutability.is_some() {
                    return Err(Error::new_spanned(ty, "uniform buffers must be read-only"));
                }
                // Every lane reads element zero. The buffer can contain other elements.
                checks.push(quote!(#ident.check(__gpu_device,1,false,stringify!(#ident))?;));
            } else {
                checks.push(
                    quote!(#ident.check(__gpu_device, __gpu_n, #exact, stringify!(#ident))?;),
                );
            }
            if mutability.is_some() {
                if p.attrs.iter().any(|a| a.path().is_ident("cpu_point")) {
                    point = Some((host.len() - 1, ident.clone(), scalar.clone()));
                }
                invalidate.push(quote!(#ident.invalidate();));
                output = true;
                host_slices.push(quote!(let #local = #ident.host_mut();));
            } else {
                host_slices.push(quote!(let #local = #ident.host();));
            }
            gpu.push(quote!(#ident.arg()));
            scalar
        } else {
            let mut length = None;
            let mut literal = None;
            let mut dimension = None;
            let mut batch = None;
            for attr in &p.attrs {
                if attr.path().is_ident("literal") {
                    literal = Some(attr.parse_args::<syn::LitInt>()?.base10_parse::<i32>()?);
                }
                if attr.path().is_ident("fold_span") {
                    let span = attr.parse_args::<syn::Ident>()?;
                    if indices.len() != 1
                        || ordered
                        || single
                        || fold.replace((ident.clone(), span)).is_some()
                    {
                        return Err(Error::new_spanned(
                            attr,
                            "expected a grouped one-dimensional launch",
                        ));
                    }
                }
                partial_tile |= attr.path().is_ident("tile_tail");
                if (attr.path().is_ident("tile_width") || attr.path().is_ident("tile_tail"))
                    && (ordered
                        || indices.len() != 1
                        || tile_width.replace(ident.clone()).is_some()
                        || !matches!(&*ty, Type::Path(t) if t.path.is_ident("i32")))
                {
                    return Err(Error::new_spanned(
                        attr,
                        "expected one i32 lane count on a 1D tile kernel",
                    ));
                }
                if attr.path().is_ident("cpu_batch") {
                    let width = attr.parse_args::<syn::LitInt>()?.base10_parse::<usize>()?;
                    if !ordered
                        || width == 0
                        || width > i32::MAX as usize
                        || cpu_batch.replace(width).is_some()
                    {
                        return Err(Error::new_spanned(
                            attr,
                            "expected one positive ordered CPU batch",
                        ));
                    }
                    batch = Some(width);
                }
                if attr.path().is_ident("index_limit") {
                    let n = attr.parse_args::<syn::LitInt>()?.base10_parse::<i32>()?;
                    checks.push(quote!{
                        if #ident<0 || #ident>=#n {return Err(concat!("vector selector out of range for ",stringify!(#ident)).into());}
                    });
                }
                if attr.path().is_ident("positive") {
                    checks.push(
                        quote!(if #ident<=0{return Err("range stride must be positive".into());}),
                    );
                }
                if attr.path().is_ident("axis") {
                    let pos = attr.parse_args::<Axis>()?;
                    if pos.index >= pos.rank {
                        return Err(Error::new_spanned(attr, "invalid array axis"));
                    }
                    dimension = Some(pos);
                }
                if attr.path().is_ident("length") {
                    length = Some(attr.parse_args::<syn::Ident>()?);
                }
            }
            let value = if let Some(number) = literal {
                args_init.push(quote!(let #ident=#number;));
                quote!(#ident)
            } else if let Some(width) = batch {
                quote!(#width as i32)
            } else if let Some(Axis {
                buffer,
                rank,
                index,
            }) = dimension
            {
                checks.push(
                    quote! {let #ident=#buffer.dimensions(#rank,&__gpu_shape)?[#index] as i32;},
                );
                quote!(#ident)
            } else if let Some(buffer) = length {
                quote!(#buffer.len() as i32)
            } else if let Some(extent) = p.attrs.iter().find(|a| a.path().is_ident("extent")) {
                let axis = extent
                    .parse_args::<syn::LitInt>()?
                    .base10_parse::<usize>()?;
                if axis >= indices.len() || !matches!(&*ty,Type::Path(t) if t.path.is_ident("i32"))
                {
                    return Err(Error::new_spanned(
                        extent,
                        "extent requires a valid axis and i32",
                    ));
                }
                quote!(__gpu_logical_shape[#axis] as i32)
            } else {
                args.push(quote!(#ident: #ty));
                quote!(#ident)
            };
            host_scalars.push(quote!(let #local = #value;));
            if batch.is_some() {
                gpu.push(quote!(1i32));
            } else {
                gpu.push(value);
            }
            &ty
        };
        if !matches!(&**scalar, Type::Path(t) if ["f32","f64","i32","i64","u64","u32","u16","i16","u8"].iter().any(|s|t.path.is_ident(s)))
        {
            return Err(Error::new_spanned(
                scalar,
                "supported kernel types are f32, f64, i32, i64, u64, u32, u16, i16, u8",
            ));
        }
    }
    let rank = indices.len();
    if group_columns && grouping.is_none() {
        return Err(Error::new_spanned(
            name,
            "missing primary grouped destination",
        ));
    }
    if grouping.is_some() {
        if rank != 1
            || ordered
            || single
            || cpu_batch.is_some()
            || tile_width.is_some()
            || fold.is_some()
        {
            return Err(Error::new_spanned(
                name,
                "grouped launches require a one-dimensional mapping",
            ));
        }
        bindings += 2;
    }
    if !(1..=3).contains(&rank) || !output {
        return Err(Error::new_spanned(
            name,
            "expected 1 to 3 leading usize indices and at least one mutable output slice",
        ));
    }
    let (dim_type, shape) = if rank == 1 {
        (quote!(usize), quote!([__gpu_dim]))
    } else {
        (quote!([usize;#rank]), quote!(__gpu_dim))
    };
    let axes: Vec<_> = (1..rank).map(|a| format_ident!("__gpu_axis{a}")).collect();
    let axis_values: Vec<_> = (1..rank).map(|a| quote!(__gpu_shape[#a] as u32)).collect();
    let mut coords = vec![];
    let mut position = quote!(__gpu_pos);
    for axis in axes.iter().rev() {
        coords.push(quote!((#position) % (#axis as usize)));
        position = quote!((#position) / (#axis as usize));
    }
    coords.push(position);
    coords.reverse();
    let mut device_body = block.clone();
    let mut returns = DeviceReturn {
        ordered,
        grouped: grouping.is_some(),
        in_loop: false,
        error: None,
        branches: 0,
        exits: false,
    };
    syn::visit_mut::VisitMut::visit_block_mut(&mut returns, &mut device_body);
    if let Some(error) = returns.error {
        return Err(error);
    }
    let body = &device_body.stmts;
    // One ordered stream is a portable (slow) way to preserve the
    // previous value of an atomic operation. A local exit must only
    // end that iteration. All normal validation uses the logical size.
    let cpu_step = cpu_batch.unwrap_or(1usize);
    let mut extra = quote!();
    let mut extra_args = quote!();
    let mut cpu_loop = quote! {
        for __gpu_pos in (0..__gpu_n).step_by(#cpu_step) {
            __gpu_element(#(#coords,)* #(#host),*);
        }
    };
    let mut cpu_params = params.clone();
    if let Some((slot, ident, scalar)) = point {
        if invalidate.len() != 1
            || rank != 1
            || single
            || ordered
            || cpu_batch.is_some()
            || grouping.is_some()
            || map_reduce
            || tile_width.is_some()
            || fold.is_some()
        {
            return Err(Error::new_spanned(
                ident,
                "expected one direct scalar output",
            ));
        }
        // Only the CPU ABI changes. The device kernel still takes a slice.
        cpu_params[slot] = quote!(mut #ident: ::gpu_execution::point::Point<'_, #scalar>);
        let destination = &host[slot];
        let mut inputs = host.clone();
        inputs[slot] = format_ident!("__gpu_point");
        cpu_loop = quote! {
            ::gpu_execution::point::execute(&mut #destination[..__gpu_n], |__gpu_pos,__gpu_point| {
                __gpu_element(__gpu_pos, #(#inputs),*);
            });
        };
    }
    if let Some(plan) = dots {
        if rank == 2
            && cpu_batch.is_none()
            && grouping.is_none()
            && !map_reduce
            && tile_width.is_none()
            && fold.is_none()
            && invalidate.len() == 1
        {
            checks.push(plan.validate(&gpu));
            cpu_loop = plan.render(&host, &cpu_loop);
        }
    }
    let adjustable = !ordered && !single && grouping.is_none();
    let tiled = adjustable && rank > 1 && !map_reduce && tile_width.is_none() && fold.is_none();
    let multiple =
        adjustable && !returns.exits && !map_reduce && tile_width.is_none() && fold.is_none();
    let kind = if map_reduce || fold.is_some() {
        "Reduction"
    } else if grouping.is_some() {
        "Atomic"
    } else if hints.sparse {
        "Sparse"
    } else if hints.indexed {
        "GatherScatter"
    } else if hints.irregular {
        "Irregular"
    } else if returns.branches >= 6 {
        "Nonlinear"
    } else if rank == 3 {
        "Stencil3d"
    } else if rank == 2 {
        "Stencil2d"
    } else if bindings >= 5 {
        "Iterative"
    } else {
        "Elementwise"
    };
    let family = family.unwrap_or_else(|| format_ident!("{}", kind));
    let precision = match (double, float) {
        (true, true) => quote!(Mixed),
        (true, false) => quote!(F64),
        (false, true) => quote!(F32),
        (false, false) => quote!(Integer),
    };
    let mut tune_parameter = quote!();
    let mut tune_argument = quote!();
    let (execution, count, lanes) = if grouping.is_some() {
        extra = quote!(__gpu_offsets:&[i32], __gpu_ids:&[i32],);
        extra_args = quote!(__gpu_rows.offsets().arg(), __gpu_rows.members().arg(),);
        cpu_loop = quote! {
            for &__gpu_id in &__gpu_rows.members().host()[..__gpu_rows.active()] {
                let __gpu_pos=__gpu_id as usize;
                __gpu_element(#(#coords,)* #(#host),*);
            }
        };
        // One invocation owns the row. CubeCL has no continue or labelled
        // break, so give a returning member its own single-pass loop.
        // A break then falls through to the next member of this row.
        let member = if returns.exits {
            quote! { loop { #device_body break; } }
        } else {
            quote! { #(#body)* }
        };
        (
            quote! {
                let __gpu_row=ABSOLUTE_POS;
                if __gpu_row+1usize < __gpu_offsets.len(){
                    let __gpu_start=__gpu_offsets[__gpu_row];
                    let __gpu_end=__gpu_offsets[__gpu_row+1usize];
                    for __gpu_entry in __gpu_start..__gpu_end{
                        let __gpu_pos=__gpu_ids[__gpu_entry as usize] as usize;
                        #(let #indices=#coords;)*
                        #member
                    }
                }
            },
            quote!(__gpu_rows.groups()),
            quote!(::gpu_execution::LANES),
        )
    } else if ordered {
        (
            quote! {
                for __gpu_i in 0u32..__gpu_count{
                    let __gpu_pos=__gpu_i as usize;
                    #(let #indices=#coords;)*
                    #(#body)*
                }
            },
            quote!(1usize),
            quote!(1u32),
        )
    } else {
        let element = quote! {
            if __gpu_pos < __gpu_count as usize {
                #(let #indices = #coords;)*
                #(#body)*
            }
        };
        // Linear schedules use the same flat-to-coordinate mapping as the
        // CPU, even for a multidimensional Warp launch. A local return
        // must never prevent this lane processing a subsequent element.
        let tile_position = if tiled {
            tune_parameter = quote!(#[comptime] __gpu_tiled:bool,);
            tune_argument = quote!(__gpu_plan.tiled,);
            let w = axes.last().unwrap();
            let row = if rank == 2 {
                quote!(ABSOLUTE_POS_Y as usize)
            } else {
                let h = &axes[0];
                quote!((ABSOLUTE_POS_Z as usize * #h as usize + ABSOLUTE_POS_Y as usize))
            };
            let valid = if rank == 2 {
                quote!((ABSOLUTE_POS_Y as usize) < __gpu_count as usize / #w as usize)
            } else {
                let h = &axes[0];
                quote!((ABSOLUTE_POS_Y as usize) < #h as usize && (ABSOLUTE_POS_Z as usize) < __gpu_count as usize / #w as usize / #h as usize)
            };
            quote! {
                if comptime!(__gpu_tiled) {
                    __gpu_pos=__gpu_count as usize;
                    if (ABSOLUTE_POS_X as usize) < #w as usize && (#valid) {
                        __gpu_pos=#row * #w as usize + ABSOLUTE_POS_X as usize;
                    }
                }
            }
        } else {
            quote!()
        };
        let code = if multiple {
            tune_parameter.extend(quote!(#[comptime] __gpu_items:usize,));
            tune_argument.extend(quote!(__gpu_plan.items as usize,));
            quote! {
                #[unroll]
                for __gpu_item in 0..__gpu_items {
                    let mut __gpu_pos=(CUBE_POS as usize * __gpu_items + __gpu_item)*CUBE_DIM as usize + UNIT_POS as usize;
                    #tile_position
                    #element
                }
            }
        } else if tiled {
            quote! {let mut __gpu_pos=ABSOLUTE_POS; #tile_position #element}
        } else {
            quote! {let __gpu_pos=ABSOLUTE_POS; #element}
        };
        (code, quote!(__gpu_n), quote!(::gpu_execution::LANES))
    };
    let plan = if grouping.is_some() {
        // One invocation owns a complete destination, including every
        // colliding member in source order. Tune only the row grid.
        quote! {
            let __gpu_groups=__gpu_rows.groups();
            let __gpu_plan=__gpu_device.plan_launch(__gpu_groups,&[__gpu_groups],::gpu_execution::tuning::Kernel{
                id:#kernel_id,family: ::gpu_execution::tuning::Family::Atomic,
                precision: ::gpu_execution::tuning::Precision::#precision,multiple:false,tiled:false,
            })?;
        }
    } else if adjustable {
        quote! {
            let __gpu_plan=__gpu_device.plan_launch(__gpu_n,&__gpu_shape,::gpu_execution::tuning::Kernel{
                id:#kernel_id,family: ::gpu_execution::tuning::Family::#family,
                precision: ::gpu_execution::tuning::Precision::#precision,multiple:#multiple,tiled:#tiled,
            })?;
        }
    } else {
        quote! {
            let __gpu_plan=::gpu_execution::tuning::Launch{
                count:__gpu_device.dispatch_count(#count)?,
                dim: ::gpu_execution::cubecl::prelude::CubeDim::new_1d(#lanes),items:1,tiled:false
            };
        }
    };
    let accel = if cfg!(feature = "accelerator") {
        quote! {
            if let Some(__gpu_accel) = __gpu_device.accelerator() {
                mod __gpu_compiled {
                    use ::gpu_execution::cubecl;
                    use cubecl::prelude::*;
                    #[cube(launch)]
                    pub fn run(__gpu_count: u32, #tune_parameter #extra #(#axes: u32,)* #(#params),*) {
                        #execution
                    }
                }
                #plan
                __gpu_compiled::run::launch(&__gpu_accel.client,
                    __gpu_plan.count,
                    __gpu_plan.dim,
                    __gpu_n as u32, #tune_argument #extra_args #(#axis_values,)* #(#gpu),*);
                __gpu_device.submitted();
                return Ok(());
            }
        }
    } else {
        quote!()
    };
    // Tile launches receive the full logical extent. All read-only inputs
    // (including gather tables) are checked against it before shadowing
    // the shape with the number of complete, non-overlapping groups.
    let validation = if map_reduce {
        if grouping.is_some() || ordered || single || fold.is_some() || tile_width.is_some() {
            return Err(Error::new_spanned(
                name,
                "reduction channels require an independent map",
            ));
        }
        quote! {
            #(#output_checks)*
            #(#checks)*
            let __gpu_n=__gpu_n.div_ceil(32);
        }
    } else if let Some((width, span)) = fold {
        if tile_width.is_some() {
            return Err(Error::new_spanned(
                name,
                "cannot combine two folding geometries",
            ));
        }
        quote! {
            if #width<=0 || #span<=0 || #width % #span!=0 {
                return Err("partial span must positively divide group width".into());
            }
            #(#checks)*
            let __gpu_n=__gpu_n.div_ceil((#width/#span) as usize);
            let __gpu_shape=[__gpu_n];
            #(#output_checks)*
        }
    } else if let Some(width) = tile_width {
        quote! {
            if #width<=0 || (!#partial_tile && !__gpu_n.is_multiple_of(#width as usize)){
                return Err("launch must contain complete logical tiles".into());
            }
            #(#checks)*
            let __gpu_n=__gpu_n.div_ceil(#width as usize);
            let __gpu_shape=[__gpu_n];
            #(#output_checks)*
        }
    } else {
        quote! {#(#output_checks)* #(#checks)*}
    };
    Ok(quote! {
        #(#attrs)*
        #[allow(clippy::too_many_arguments)]
        #vis fn #name(__gpu_device: &::gpu_execution::Device, __gpu_dim: #dim_type, #(#args),*) -> ::gpu_execution::Result<()> {
            #(#args_init)*
            let __gpu_shape = #shape;
            let __gpu_logical_shape=__gpu_shape;
            let __gpu_n = ::gpu_execution::launch_size(&__gpu_shape)?;
            __gpu_device.require(#double,#bindings)?;
            if #signed_short && !__gpu_device.supports_i16(){return Err("kernel requires 16-bit signed storage and arithmetic".into());}
            if #short && !__gpu_device.supports_u16(){return Err("kernel requires 16-bit unsigned storage and arithmetic".into());}
            if #byte && !__gpu_device.supports_u8(){return Err("kernel requires 8-bit unsigned storage and arithmetic".into());}
            if #wide_integer && !__gpu_device.supports_i64(){return Err("kernel requires signed 64-bit integers".into());}
            if #wide_unsigned && !__gpu_device.supports_u64(){return Err("kernel requires unsigned 64-bit integers".into());}
            #validation
            if #single && __gpu_n != 1 {return Err("scalar kernel requires a single invocation".into());}
            #grouping
            #(#invalidate)*
            #accel
            #[allow(clippy::too_many_arguments)]
            fn __gpu_element(#(#indices: usize,)* #(#cpu_params),*) #block
            #(let #axes = #axis_values;)*
            // Resolve lengths before borrowing writable storage. During a
            // synchronous launch the slices cannot be rebound or resized.
            // host_mut invalidates cached proofs once for the whole loop.
            #(#host_scalars)*
            #(#host_slices)*
            #cpu_loop
            __gpu_device.submitted();
            Ok(())
        }
    })
}

#[cfg(feature = "warp")]
mod warp {
    use super::*;
    struct Input {
        name: syn::Ident,
        source: syn::LitStr,
    }
    impl syn::parse::Parse for Input {
        fn parse(input: syn::parse::ParseStream<'_>) -> syn::Result<Self> {
            let name = input.parse()?;
            input.parse::<syn::Token![,]>()?;
            Ok(Self {
                name,
                source: input.parse()?,
            })
        }
    }
    pub fn compile(input: TokenStream, file: bool) -> TokenStream {
        let Input { name, source } = parse_macro_input!(input as Input);
        let fail = |e: String| TokenStream::from(Error::new(source.span(), e).into_compile_error());
        let (translated, include) = if file {
            let path = std::path::PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").unwrap())
                .join(source.value());
            let content = match std::fs::read_to_string(&path) {
                Ok(text) => text,
                Err(e) => return fail(format!("{}: {e}", path.display())),
            };
            let linked = match warp_import::audit_path(&path, &content, None) {
                Ok(t) => t,
                Err(e) => return fail(e),
            };
            let mut paths = vec![path.to_string_lossy().into_owned()];
            for dep in linked.dependencies {
                paths.push(dep.path.to_string_lossy().into_owned());
            }
            (
                warp_import::select(linked.findings, &name.to_string()),
                quote!(#(const _: &str=include_str!(#paths);)*),
            )
        } else {
            (
                warp_import::translate(&source.value(), &name.to_string()),
                quote!(),
            )
        };
        match translated {
            Ok(t) => {
                let f = syn::parse_file(&t.rust).expect("validated translation");
                quote!(#include #f).into()
            }
            Err(e) => fail(format!("Warp kernel {name}: {e}")),
        }
    }
}

/// Translate a named kernel from an inline Warp source literal.
#[cfg(feature = "warp")]
#[proc_macro]
pub fn warp_source(input: TokenStream) -> TokenStream {
    warp::compile(input, false)
}

/// Translate one named kernel from a path relative to the consuming crate.
#[cfg(feature = "warp")]
#[proc_macro]
pub fn import_warp(input: TokenStream) -> TokenStream {
    warp::compile(input, true)
}

// CubeCL spells an early exit from one invocation as terminate!(). Normal
// Rust return remains inside the per-element host function.
struct DeviceReturn {
    ordered: bool,
    grouped: bool,
    in_loop: bool,
    branches: usize,
    exits: bool,
    error: Option<Error>,
}
impl syn::visit_mut::VisitMut for DeviceReturn {
    fn visit_expr_mut(&mut self, expr: &mut syn::Expr) {
        self.branches += usize::from(matches!(expr, syn::Expr::If(_)));
        if matches!(expr, syn::Expr::Return(r) if r.expr.is_none()) {
            self.exits = true;
            if self.ordered {
                self.error = Some(Error::new_spanned(
                    expr,
                    "use a per-item guard instead of return inside ordered kernels",
                ));
            } else if self.grouped && self.in_loop {
                self.error = Some(Error::new_spanned(
                    expr,
                    "return inside a grouped kernel loop is unsupported. Use a per-member guard",
                ));
            } else if self.grouped {
                *expr = syn::parse_quote!(break);
            } else {
                *expr = syn::parse_quote!(terminate!());
            }
        } else {
            let in_loop = self.in_loop;
            self.in_loop |= matches!(
                expr,
                syn::Expr::Loop(_) | syn::Expr::While(_) | syn::Expr::ForLoop(_)
            );
            syn::visit_mut::visit_expr_mut(self, expr);
            self.in_loop = in_loop;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grouped_return_cannot_target_an_inner_loop() {
        let kernel = syn::parse_quote! {
            fn visit(i: usize, keys: &[i32], #[group_rows(keys, None, false, false)] y: &mut [i32]) {
                for j in 0..i {
                    if j > 3 {
                        return;
                    }
                }
                y[keys[i] as usize] += 1;
            }
        };
        let error = expand(kernel, false, false, false).unwrap_err();
        assert!(error
            .to_string()
            .contains("return inside a grouped kernel loop"));
    }
}
