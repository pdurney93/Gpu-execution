// SPDX-License-Identifier: AGPL-3.0-only
use std::{env, path::PathBuf, process::Command};

fn main() {
    let hydrology = std::env::var_os("CARGO_FEATURE_HYDROLOGY").is_some();
    println!("cargo:rerun-if-changed=shaders");
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let mut list = String::new();
    for (group, kernels) in [
        (
            "multigrid",
            "stage differentiate diagonal aggregate initialize relax restrict_grid prolong residual gather coarse factor_lines solve_lines solve_triplet short_triplets restrict_lines",
        ),
        ("vector", "tvd_sweep tvd_action tvd_residual tvd_defect fv_precondition fv_action fv_residual fv_norm physical budget budget_sum jacobian verify project combine metrics seed seed_norm scaled_rhs scaled_norm"),
        ("sweeps", "local_sweeps local_interpolate"),
        ("column", "column"),
        ("uzf","uzf_balance uzf_action uzf_sources uzf_trial uzf_export"),
        ("lake", "lake_balance lake_action"),
        ("stream", "mixed_route mixed_wave_route route slope wave_route wave_slope section_route section_slope section_wave_route section_wave_slope channel_memory channel_source channel_bind channel_action"),
        ("transport", "tr_scale tr_assemble tr_flux tr_limit tr_update tr_report tr_sample tvd_trial tvd_limit ht_bulk ht_faces ht_assemble ht_budget ht_report"),
        ("leaf", "lf_init lf_auto_clear lf_auto_pick lf_auto_cap lf_auto_report lf_begin lf_seed lf_ring lf_pack lf_edges lf_queue lf_sc_enter lf_sc_cap lf_sc_begin lf_sc_wave lf_sc_clear lf_sc_reserve lf_sc_limit lf_sc_save lf_sc_restore lf_sc_clock lf_sc_integral lf_source lf_predict lf_face lf_decide lf_gr_system lf_gr_links lf_gr_refresh lf_gr_init lf_gr_smooth lf_gr_restrict lf_gr_prolong lf_gr_post lf_gr_dot lf_gr_beta lf_gr_direction lf_gr_action lf_gr_alpha lf_gr_update lf_gr_next lf_gr_residual lf_gr_check lf_gr_correct lf_donor lf_accept lf_update lf_commit lf_ad_rewind lf_ad_clock lf_ad_check lf_ad_raw lf_ad_clear lf_ad_seed lf_ad_start lf_ad_predict lf_ad_face lf_ad_limit lf_ad_accept lf_ad_update lf_ad_pull_update lf_ad_pull_limit lf_ad_pull_face lf_ad_pull_predict lf_ad_pull_first lf_ad_gr_seed lf_ad_gr_row lf_ad_gr_finish"),
        ("surface", "sw_init sw_begin sw_source sw_queue sw_predict sw_flux sw_decide sw_donor sw_commit sw_pump_save sw_pump_apply sw_link_save sw_link_request sw_link_budget sw_link_accept sw_link_apply sw_ad_link_state sw_ad_link_request sw_ad_link_budget sw_ad_link_accept sw_ad_link_update sw_ad_link_gather sw_status sw_report sw_gr_screen sw_gr_choose sw_gr_mark sw_gr_pack sw_gr_enable sw_gr_local_predict sw_gr_local_flux sw_gr_local_advance sw_gr_next sw_gr_local_average sw_gr_limit sw_gr_matrix sw_gr_select sw_gr_sweep sw_gr_pcg sw_gr_mid sw_gr_check sw_gr_correct sw_gr_save sw_gr_restore sw_ad_lo_rewind sw_ad_lo_mid sw_ad_lo_contact sw_ad_lo_predict sw_ad_lo_slope sw_ad_lo_gather sw_ad_lo_flux sw_ad_lo_update sw_ad_lo_average sw_ad_gr_stage sw_ad_gr_seed sw_ad_gr_rhs sw_ad_gr_check sw_ad_gr_velocity sw_ad_gr_correct sw_ad_source sw_ad_predict sw_ad_face sw_ad_limit sw_ad_update sw_ad_clear sw_ad_seed sw_ad_rewind sw_ad_post sw_ad_budget sw_ad_contact sw_ad_mid sw_ad_slope sw_ad_pre sw_ad_forcing"),
        ("plane", "roots join labels grounded local_plane confirm_plane install_plane diagonal_plane interpolate assemble_plane"),
        ("scalar", "rotate backsolve correction trial gradient check_gradient"),
    ] {
        if !hydrology && matches!(group,"plane"|"stream"|"lake"|"uzf"|"sweeps") {continue;}
        for name in kernels.split_whitespace() {
            if !hydrology && matches!(name,"scaled_rhs"|"scaled_norm") {continue;}
            for mode in if group == "vector" {
                &["shared", "shuffle", "lanes", "tree"][..]
            } else {
                &[""][..]
            } {
                // Only shaders that access live preconditioned vectors
                // need a storage variant. The trial always backs up FP64
                // heads in the dead Z allocation.
                let widths: &[u32] = match name {
                    "initialize" | "relax" | "coarse" | "residual" | "restrict_grid"
                    | "solve_lines" | "solve_triplet" | "short_triplets" | "restrict_lines" | "prolong" | "jacobian" | "correction" | "channel_action" | "lake_action" | "uzf_action" => &[32, 64],
                    _ => &[0],
                };
                for &width in widths {
                    let variants = match name {
                        "differentiate" => &[1][..],
                        "gradient" | "seed" => &[0, 1][..],
                        "budget" => &[0, 1, 5][..],
                        "metrics" => &[0, 1, 2, 3][..],
                        "stage" => &[0, 1, 2, 3, 5][..],
                        "physical" => &[0, 1, 2, 3, 4, 5][..],
                        "trial" => &[0, 2, 4, 5][..],
                        "jacobian" | "verify" => &[0, 1, 2, 3][..],
                        "prolong" | "correction" | "relax" | "residual" | "restrict_grid" | "gather" => &[0, 2][..],
                        _ => &[0][..],
                    };
                    for &variant in variants {
                        if !hydrology && variant != 0 {continue;}
                        compile(&out, group, name, mode, width, variant);
                        let id = format!("{name}{mode}");
                        let file = format!("/{id}{width}{variant}.spv");
                        list.push_str(&format!(
                            r#"("{name}","{mode}",{width},{variant},include_bytes!(concat!(env!("OUT_DIR"),"{file}"))),"#
                        ));
                    }
                }
            }
        }
    }
    std::fs::write(
        out.join("shaders.rs"),
        format!("const SHADERS:&[(&str,&str,u32,u8,&[u8])]=&[{list}];"),
    )
    .unwrap();
}

fn compile(out: &std::path::Path, group: &str, name: &str, mode: &str, width: u32, variant: u8) {
    let id = format!("{name}{mode}{width}{variant}");
    let folder = if matches!(group, "plane" | "stream" | "lake" | "uzf") {
        "shaders/physics"
    } else {
        "shaders"
    };
    let file = out.join(format!("{id}.spv"));
    let output = Command::new("glslangValidator")
        .args(["--target-env", "vulkan1.1", "-V", "-Ishaders"])
        .arg(format!("-D{}=1", name.to_uppercase()))
        .arg(format!("-DMODE_{}=1", mode.to_uppercase()))
        .arg(format!("-DZ_WIDTH={width}"))
        .arg(format!("-DSTREAMS={}", u8::from(matches!(variant, 3 | 5))))
        .arg(format!(
            "-DHEAD_PAIR={}",
            u8::from(matches!(variant, 4 | 5))
        ))
        .arg(format!("-DCONVERTIBLE={}", u8::from(variant != 0)))
        .arg(format!(
            "-DDIRECTED={}",
            u8::from(matches!(variant, 2 | 4) || matches!(group, "plane" | "sweeps"))
        ))
        .arg(format!("{folder}/{group}.comp"))
        .arg("-o")
        .arg(&file)
        .output()
        .expect("install glslangValidator");
    assert!(
        output.status.success(),
        "{} {} {}",
        name,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let status = Command::new("spirv-val")
        .args(["--target-env", "vulkan1.1"])
        .arg(file)
        .status()
        .expect("install SPIR-V Tools");
    assert!(status.success());
}
