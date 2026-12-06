#!/usr/bin/env python3
import argparse, datetime, os, subprocess, time
ROOT=os.getcwd(); OUT=os.path.join(ROOT,"outputs/v2/stage2_adpr_saved_20261206")
HELPER=os.path.join(ROOT,"scripts/v2/run_one_stage2_adpr_saved.sh")
SETTINGS=[("Setting1_M_clean","M"),("Setting1_M_dev_clean","M_dev"),("Setting1_M3_clean","M3")]
SEEDS=[1,2,3]
ap=argparse.ArgumentParser(); ap.add_argument("--transport",required=True,choices=["donor","linear","deepsets","elpg"]); ap.add_argument("--gpu",required=True,choices=["cuda:0","cuda:1","cuda:2","cuda:3"]); args=ap.parse_args()
os.makedirs(OUT,exist_ok=True)
jobs=[(s,seed,"%s_%s_s%s"%(args.transport,tag,seed)) for s,tag in SETTINGS for seed in SEEDS]
log_path=os.path.join(OUT,"scheduler_%s.log"%args.transport)
def log(m):
 line="[%s] %s"%(datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),m); print(line,flush=True); open(log_path,"a",encoding="utf-8").write(line+"\n")
def done(n): return os.path.exists(os.path.join(OUT,n,"summary.json"))
active=[]; nxt=0; ok=0; bad=[]; slots=3
log("START %s gpu=%s jobs=%d"%(args.transport,args.gpu,len(jobs)))
while nxt<len(jobs) or active:
 while nxt<len(jobs) and len(active)<slots:
  setting,seed,name=jobs[nxt]; nxt+=1
  if done(name): log("SKIP "+name); ok+=1; continue
  p=subprocess.Popen(["bash",HELPER,args.transport,setting,str(seed),args.gpu],cwd=ROOT,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
  active.append([p,name]); log("LAUNCH "+name)
 time.sleep(8); still=[]
 for p,name in active:
  c=p.poll()
  if c is None: still.append([p,name])
  else:
   if c==0: ok+=1; log("DONE "+name)
   else: bad.append((name,c)); log("FAIL %s %s"%(name,c))
 active=still
log("FINISH %s ok=%d bad=%d"%(args.transport,ok,len(bad)))
if bad: open(os.path.join(OUT,"failures_%s.txt"%args.transport),"w").write("\n".join("%s\t%s"%b for b in bad))
