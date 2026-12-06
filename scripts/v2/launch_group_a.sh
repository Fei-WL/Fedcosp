#!/bin/bash
cd /home/fwl/Project/fedcosp
setsid nohup bash scripts/v2/run_one_step2consist_group.sh step2consistG1_M_s5678 Setting1_M_clean 5678 cuda:0 1.0 3 > /tmp/job_g1_5678.log 2>&1 &
setsid nohup bash scripts/v2/run_one_step2consist_group.sh step2consistG1_M_s9 Setting1_M_clean 9 cuda:0 1.0 3 > /tmp/job_g1_9.log 2>&1 &
setsid nohup bash scripts/v2/run_one_step2consist_group.sh step2consistG1_M_s123 Setting1_M_clean 123 cuda:3 1.0 3 > /tmp/job_g1_123.log 2>&1 &
setsid nohup bash scripts/v2/run_one_step2consist_group.sh step2consistG1_M_s2025 Setting1_M_clean 2025 cuda:3 1.0 3 > /tmp/job_g1_2025.log 2>&1 &
sleep 12
ps -eo cmd | grep run_one | grep -v grep | wc -l
