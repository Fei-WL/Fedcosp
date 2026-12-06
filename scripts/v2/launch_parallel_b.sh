#!/bin/bash
cd /mnt/big_disk/wlfei/Project/fedcosp_v2
setsid nohup bash scripts/v2/run_one_fedsc_faithful_4090.sh fedsc_faithful_M3_s123 Setting1_M3_clean 123 cuda:0 > /tmp/job_M3_s123.log 2>&1 &
setsid nohup bash scripts/v2/run_one_fedsc_faithful_4090.sh fedsc_faithful_M3_s2025 Setting1_M3_clean 2025 cuda:0 > /tmp/job_M3_s2025.log 2>&1 &
setsid nohup bash scripts/v2/run_one_step2consist_4090.sh step2consist_M_s1234 Setting1_M_clean 1234 cuda:1 > /tmp/job_consist.log 2>&1 &
sleep 15
pgrep -af "run_one_" | wc -l
