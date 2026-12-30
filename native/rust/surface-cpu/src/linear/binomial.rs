// SPDX-License-Identifier: AGPL-3.0-only
// For b scratch slots the marginal replay cost t+1 extends through
// C(b+1+t,b+1) steps. Split that binomial interval between the left
// prefix and the suffix which temporarily uses one checkpoint.
// The input clock is bounded to 2^24 steps, and b to 32.
pub(crate) fn split(count: usize, slots: usize) -> usize {
    let rank = slots as u64 + 1;
    let n = count as u64;
    let (mut size, mut previous, mut t) = (1_u64, 1_u64, 0_u64);
    while size < n {
        previous = size;
        t += 1;
        size = size * (rank + t) / t;
    }
    let lower = previous * (t - 1) / (rank + t - 1);
    previous.min(n - (previous - lower)).max(1) as usize
}
