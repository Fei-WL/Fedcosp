#!/bin/bash
cd /home/fwl/Project/fedcosp
setsid nohup bash scripts/v2/run_one_fedsc_faithful.sh fedsc_faithful_Mdev_s9 Setting1_M_dev_clean 9 cuda:0 > /tmp/job_Mdev_s9.log 2>&1 &
setsid nohup bash scripts/v2/run_one_fedsc_faithful.sh fedsc_faithful_Mdev_s123 Setting1_M_dev_clean 123 cuda:0 > /tmp/job_Mdev_s123.log 2>&1 &
setsid nohup bash scripts/v2/run_one_fedsc_faithful.sh fedsc_faithful_Mdev_s2025 Setting1_M_dev_clean 2025 cuda:3 > /tmp/job_Mdev_s2025.log 2>&1 &
setsid nohup bash scripts/v2/run_one_fedsc_faithful.sh fedsc_faithful_M3_s9 Setting1_M3_clean 9 cuda:3 > /tmp/job_M3_s9.log 2>&1 &
sleep 15
pgrep -af "run_one_fedsc" | wc -l
