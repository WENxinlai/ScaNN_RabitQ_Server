# Superseded diagnostic-branch source

First run retained for traceability, excluded from final selection and figures. Source review found the profile-only output loop incorrectly changed from four counters to eight during packed-load unrolling. Production uses PROFILE=false. Sanitizers did not report an error, but the source was corrected to four counters. All safety checks and formal measurements are rerun using corrected source in ../20261011_sift_twowarp/. No original raw data discarded.
