# Mac DS4.1 1214 local engineering snapshot, 2026-12-23

This is a source synchronization branch, not a new upstream release or a
reproducible-binary attestation. The local lab had independent history.
The comparison anchor is upstream v26.11.3; this is not a claim that the
actual executable's version is v26.11.3 (the running API reports 26.11.1).
The local host snapshot had HEAD 7a9942f615a5abd6251c51001598a434715ccedc,
root cdbca19148ba7aec39b562cb65add988228d306a. The 2026-12-19 prefill AB
source has additional DS4 and Responses edits, which are preserved here.
The running production binary was not recompiled or changed by this sync.

Local runtime profile: 294912 context; 32768 max output; 16384 prefill
chunk; no PLD; DSpark enabled; 8 GiB RAM prefix cache and 10 GB disk cache.
TurboEXL3 2.25bpw, streamed experts, Rank2. Model assets, cache, generated
binaries, local lab metadata and vendored imatrix corpora are not published.

The external streamed plugin patch is relative to CommunityServe/plugins
cfc3704; apply it in the matching plugin checkout if needed.
The upstream fork's existing branches and default main are left untouched.
