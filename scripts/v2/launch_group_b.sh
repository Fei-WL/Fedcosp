#!/bin/bash
cd /mnt/big_disk/wlfei/Project/fedcosp_v2
setsid nohup bash scripts/v2/run_one_step2consist_group_4090.sh step2consistG1_M_s3407 Setting1_M_clean 3407 cuda:0 1.0 3 > /tmp/job_g1_3407.log 2>&1 &
setsid nohup bash scripts/v2/run_one_step2consist_group_4090.sh step2consistG1_Mdev_s1234 Setting1_M_dev_clean 1234 cuda:0 1.0 3 > /tmp/job_g1_mdev.log 2>&1 &
setsid nohup bash scripts/v2/run_one_step2consist_group_4090.sh step2consistG1_M3_s1234 Setting1_M3_clean 1234 cuda:1 1.0 3 > /tmp/job_g1_m3.log 2>&1 &
sleep 12
ps -eo cmd | grep run_one | grep -v grep | wc -l
