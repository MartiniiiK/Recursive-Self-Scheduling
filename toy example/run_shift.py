"""Run the Figure 1 planning-time intervention with one in-memory RSS policy."""
import argparse
import json
import os
import sys
from pathlib import Path
from cell import HERE, PHASES, EVENT, instance

ROOT = HERE / "runtime"
sys.path.insert(0,str(ROOT))
os.environ["RSS_PNFILES"] = str(HERE)
import lab
import torch
from lab.full_schedule import Net, build_index
from lab.i2e_runner import I2EConfig, I2ERunner
from results_io import extract

def build_policy(args):
    if args.no_model:
        from lab.scripted_policy import I2EScriptedPolicy
        return I2EScriptedPolicy(seed=args.seed)
    from rsi.lora_lm import LoRAConfig, StepLoRAPolicy
    policy = StepLoRAPolicy(args.model, LoRAConfig(r=16, lr=args.lr,
                            max_prompt_tokens=max(3072, args.token_budget+1)))
    if args.init_ckpt:
        policy.load(args.init_ckpt)
    return policy

class EventRunner(I2ERunner):
    def _instance_line(self):
        return super()._instance_line()+"\nOrder and routing update: "+EVENT

    def _feedback_text(self):
        return "Order and routing update: "+EVENT+"\n"+super()._feedback_text()

    def _bootstrap(self):
        # Transport a bounded number of priority sequences across the event.
        # They must be decoded and replayed on the changed net before reuse.
        for i,(origin,actions) in enumerate(self.carried):
            result=self._register_actions(actions,"transfer-"+str(i),"event_revalidation")
            self.transfer_log.append(dict(origin=origin,**result))
        if not self.verified:
            raise RuntimeError("No transferred schedule replayed on the changed net")
        super()._bootstrap()
        (self.out/"event_revalidation.json").write_text(json.dumps(self.transfer_log,indent=2))

def run(args):
    if args.rounds<2 or args.rounds%2:
        raise ValueError("Use a positive even number of rounds")
    if args.init_ckpt and not args.no_model and not Path(args.init_ckpt).is_file():
        raise FileNotFoundError(args.init_ckpt)
    if args.subgroup_size < 2 or args.slots < 2*args.subgroup_size or args.slots % (2*args.subgroup_size):
        raise ValueError("slots must be a positive multiple of twice subgroup-size")
    if args.micro_batch < 1 or args.bootstrap_pool < 1:
        raise ValueError("micro-batch and bootstrap-pool must be positive")
    out=Path(args.out)
    out.mkdir(parents=True,exist_ok=False)
    (out/"protocol.json").write_text(json.dumps(vars(args),indent=2))
    torch.manual_seed(args.seed)
    import numpy as np
    import random
    np.random.seed(args.seed)
    random.seed(args.seed)
    policy=build_policy(args)
    half=args.rounds//2
    carry=[]
    for i,phase in enumerate(PHASES):
        net=Net.read(phase)
        index=build_index(net,cap=2_000_000)
        cfg=I2EConfig(instance=phase,rounds=half,slots=args.slots,plans_per_round=args.slots,
                      subgroup_size=args.subgroup_size,update_every=8,seed=args.seed+i,
                      init_ckpt=args.init_ckpt if not i else "",out_dir=str(out/phase),
                      bootstrap_pool=(args.bootstrap_pool if not i else 0),
                      bootstrap_epochs=0 if args.no_model or i else 3,
                      save_adapters="never",model=args.model,token_budget=args.token_budget,
                      reuse_evals=0,micro_batch=args.micro_batch,publish_every=1)
        runner=(EventRunner if i else I2ERunner)(policy,net,index,cfg)
        if i:
            runner.carried,runner.transfer_log=carry,[]
        start_version=policy.version
        runner.run()
        runner.write_reports()
        (runner.out/"phase.json").write_text(json.dumps(dict(global_offset=i*half,
              policy_start=start_version,policy_end=policy.version,index=index.stats,
              n_places=net.n_p,n_transitions=net.n_t,H=net.H,phase=phase,
              fingerprint=net.fingerprint),indent=1))
        if not i:
            # The appended route completes each new valve. Transition meanings
            # remain stable across phases; the resource arcs of fine boring change.
            _,_,_,layers,edges,_=instance(PHASES[1])
            valve=[stage[0] for stage in layers["V"]]
            tail=[edges.index(pair) for pair in zip(valve,valve[1:])]*2
            seen=set()
            for row in runner.store.con.execute("select draw_id,actual_json from draw "
                    "where replay_ok=1 and J is not null order by J,round_id,slot"):
                acts=json.loads(row[1])
                if tuple(acts) not in seen:
                    carry.append((row[0],acts+tail))
                    seen.add(tuple(acts))
                if len(carry)==4:
                    break
        runner.store.con.close()
    dataset = extract(out)
    output = out / "figure1_data.json"
    temporary = output.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(dataset, indent=1, allow_nan=False), encoding="utf-8")
    temporary.replace(output)
    print(f"{len(dataset['rows'])} proposals exported to {output}", flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",required=True)
    p.add_argument("--model",default=os.getenv("RSS_MODEL","Qwen/Qwen3-4B-Instruct-2507"))
    p.add_argument("--init-ckpt",default="")
    p.add_argument("--no-model",action="store_true")
    p.add_argument("--seed",type=int,default=17)
    p.add_argument("--rounds",type=int,default=48)
    p.add_argument("--slots",type=int,default=16)
    p.add_argument("--subgroup-size",type=int,default=4)
    p.add_argument("--bootstrap-pool",type=int,default=384)
    p.add_argument("--micro-batch",type=int,default=16)
    p.set_defaults(profile="i2e",lr=2e-4,token_budget=2600)
    run(p.parse_args())
