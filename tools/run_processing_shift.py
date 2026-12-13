"""Planning-time resource slowdown and restoration on the Chen2011Big benchmark series.

Run from the RSS-V2 root. No original PN file is written. See tools/PROCESSING_SHIFT.md.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
LOTS = ('11112','22222','33333')
PHASES = ('before','slowdown','recovered')
ARCHIVE = ROOT/'result/ablation'
RECORDS = ROOT/'docs/results/run_records/RSS/Chen2011Big'


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def csv_rows(path):
    with path.open(encoding='utf-8-sig',newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(path,rows):
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',newline='',encoding='utf8') as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def lookup(records,case):
    matches=[r for r in records if r['instance']==case and r['arm']=='full']
    check(len(matches)==1, f'Missing or ambiguous Full RSS archive for {case}')
    return matches[0]


def input_hashes(case):
    return lookup(read(ARCHIVE/'configs.json')['cells'],case)['pn_sha256']


def validate_inputs(source,case):
    for key,digest in input_hashes(case).items():
        file=source/f'{case}_{key}.txt'
        check(hashlib.sha256(file.read_bytes()).hexdigest()==digest,
              f'Input differs from published benchmark: {file}')


def write(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False, default=str), encoding='utf-8')
    tmp.replace(path)


def check(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def setup_files(source, dest, case):
    validate_inputs(source,case)
    nominal, slow = dest/'nominal', dest/'slow'
    for d in (nominal, slow):
        d.mkdir(parents=True)
        for kind in ('init', 'matrix'):
            name = f'{case}_{kind}.txt'
            shutil.copyfile(source/name, d/name)
    file = slow/f'{case}_init.txt'
    lines = file.read_text(encoding='utf-8-sig').splitlines()
    times = list(map(int, lines[1].split()))
    matrix = [list(map(int, row.split())) for row in
              (slow/f'{case}_matrix.txt').read_text(encoding='utf-8-sig').splitlines() if row.strip()]
    # P37 is the first single-capacity resource. Double each operation entered
    # by a transition acquiring that resource. All place numbers here are one-based.
    places = sorted({p+1 for row in matrix if row[36] < 0
                     for p in range(36) if row[p]>0 and times[p]>0})
    check(places == [2,17,34,36] and [times[p-1] for p in places]==[5,7,3,7],
          'Unexpected PN layout or processing times')
    for p in places:
        times[p-1] *= 2
    lines[1] = ' '.join(map(str, times))
    file.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return nominal, slow


def replay(pn, actions):
    m,r = pn.get_initial_state()
    j=0
    for t in actions:
        check(0<=t<pn.N_T and pn.get_enabled_transitions(m)[t], 'disabled transition')
        m,r,dt=pn.step(m,r,t)
        j+=float(dt)
    check(pn.is_goal(m,r), 'incomplete trace')
    return j


def load_control(case):
    """Read the original unperturbed Full RSS run. Never expose it to the policy."""
    with (ROOT/'result/ablation/rounds.csv').open(encoding='utf-8-sig',newline='') as f:
        ref=[r for r in csv.DictReader(f) if r['instance']==case and r['arm']=='full']
    check([int(r['round']) for r in ref]==list(range(1,49)), 'archive must contain rounds 1-48')
    ref_summary=lookup(csv_rows(ARCHIVE/'summary.csv'),case)
    value=float(read(RECORDS/case.split('_')[-1]/'bootstrap.json')['B0'])
    check(value==float(ref_summary['B0']),'bootstrap mismatch')
    rows=[]
    for r in ref:
        check(int(r['proposals'])==16, 'wrong archived budget')
        value=min(value,float(r['round_best'] or 'inf'))
        check(value==float(r['incumbent_with_bootstrap']), 'archive mismatch')
        rows.append(dict(round=int(r['round']),incumbent=value,feasible=int(r['completed'])))
    check(rows[-1]['incumbent']==float(ref_summary['online_best']) and
          sum(r['feasible'] for r in rows)==int(ref_summary['completed']) and
          int(ref_summary['online_proposals'])==768,'archive totals disagree')
    return rows


def get_config(case):
    cfg=read(RECORDS/case.split('_')[-1]/'record_config.json')
    expected={'instance':case,'search_policy':'evolve','rounds':48,'slots':16,
              'bootstrap_pool':384,'bootstrap_epochs':3,'update_every':1}
    check(all(cfg[k]==v for k,v in expected.items()),f'Incompatible archive: {case}')
    return cfg


def run(args,case):
    import rss
    import numpy as np
    import torch
    from rss.core.sim import Config, PN
    from rss.cli.run_rss import build_policy
    from rss.evolve.runner import AgentProposalV2Config, AgentProposalV2Runner
    from rss.core.full_schedule import Net

    cfg=get_config(case)
    check(torch.cuda.is_available() and args.model and Path(args.model).is_dir(),
          'Training requires a local Qwen model and CUDA')
    control=load_control(case)
    out=args.out.resolve()/case
    out.mkdir(parents=True,exist_ok=False)
    nominal,slow=setup_files(Path(Config.PN_FILES_DIR),out/'pn',case)
    length,slots=16,16
    cfg.update(rounds=length,slots=slots,plans_per_round=slots,guided_plans=slots//2,
               guided_slots=slots//2,model=args.model or '',live_plot=False,trajectory_reuse=True)
    write(out/'protocol.json',dict(case=case,rounds_per_phase=length,
          slots=slots,resource='P37',places=[2,17,34,36],factor=2,transfer_limit=48,
          files={p.relative_to(out).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
                 for p in (out/'pn').glob('*/*.txt')},config=cfg))
    random.seed(cfg['seed'])
    np.random.seed(cfg['seed'])
    torch.manual_seed(cfg['seed'])
    policy=build_policy(argparse.Namespace(no_model=False,seed=cfg['seed'],
                         model=args.model,lr=cfg['lr'],init_ckpt=''))

    class TransferRunner(AgentProposalV2Runner):
        def _register_bootstrap(self):
            if self.carry:
                for i,(old,actions) in enumerate(self.carry):
                    tag=f'transfer-{i:03d}'
                    new=replay(self._roll().pn,actions)
                    # Evolve only indexes verified round-zero seeds under this flag.
                    # It enforces verbatim actions. No SFT is called in transfer phases.
                    result=self._register_actions(list(actions),tag,'event_replay',
                                                  expect_J=new,own_distillation=True)
                    check(result.get('registered') and tuple(self.witness.traces[tag].actions)==actions,
                          f'Invalid replay {result}')
                    self.rechecked.append(dict(tag=tag,previous=old,current=new,actions=actions))
            super()._register_bootstrap()

    def phase(label,number,folder,carry):
        Config.PN_FILES_DIR=str(folder)
        net=Net.read(case)
        check(int(net.op_time[1])==(10 if folder==slow else 5),'stale net')
        dest=out/label
        params=dict(cfg,seed=cfg['seed']+number,out_dir=str(dest))
        if number:
            check(bool(carry),'no feasible schedule to carry')
            params.update(bootstrap_pool=0,bootstrap_epochs=0)
        start=policy.version
        opt=policy.opt
        runner=TransferRunner(policy,net,None,AgentProposalV2Config(**params))
        runner.carry=carry
        runner.rechecked=[]
        write(dest/'record_config.json',vars(runner.cfg))
        db=runner.store.con
        try:
            runner.run()
            if number:
                check(policy.opt is opt,'optimizer replaced at intervention')
            write(dest/'rechecked.json',runner.rechecked)
            pn=PN(case)
            archive={}
            rows=[]
            best=float('inf')
            for t in range(length+1):
                draws=list(db.execute("""SELECT slot,terminal,exact,replay_ok,rss_proposed,J,actual_json
                    FROM draw WHERE round_id=? AND (round_id=0 OR lane='system') ORDER BY slot""",(t,)))
                if t:
                    check([d[0] for d in draws]==list(range(slots)),f'{label} round {t} slots')
                valid=[]
                for slot,terminal,exact,ok,proposed,j,acts in draws:
                    if j is None or not ok or (t and (terminal!='completed' or not exact or not proposed)):
                        continue
                    seq=tuple(json.loads(acts))
                    check(replay(pn,seq)==j,'independent replay mismatch')
                    valid.append(j)
                    archive[seq]=j
                best=min([best]+valid)
                if not t:
                    check(best<float('inf'),'no verified initialization')
                    initial=best if best<float('inf') else None
                    continue
                state=db.execute('SELECT status FROM block WHERE block_id=?',(t,)).fetchone()
                check(state and state[0] in ('done','skipped'),'missing update record')
                rows.append(dict(round=number*length+t,phase=number+1,condition=folder.name,
                     feasible=len(valid),proposals=slots,round_best=min(valid,default=None),
                     incumbent=best if best<float('inf') else None,phase_start=initial,updated=int(state[0]=='done')))
            check(runner.ledger.best_J==best,'archive mismatch')
            choice=sorted((j,seq) for seq,j in archive.items())[:48]
            audit=dict(label=label,fingerprint=net.fingerprint,policy_in=start,policy_out=policy.version,
                       initial=initial,final=best,updates=sum(r['updated'] for r in rows),
                       replays=len(runner.rechecked),best_actions=choice[0][1])
            write(dest/'audit.json',audit)
            print(label,initial,best,'updates',audit['updates'],flush=True)
            return rows,choice,audit
        finally:
            db.close()

    pre,base,meta=phase('before',0,nominal,[])
    middle,pool,a1=phase('slowdown',1,slow,base)
    end,_,a2=phase('recovered',2,nominal,pool)
    check(meta['policy_out']==a1['policy_in'] and a1['policy_out']==a2['policy_in'],
          'policy restart')
    check(meta['fingerprint']!=a1['fingerprint'] and
          meta['fingerprint']==a2['fingerprint'],'incorrect phase network')
    write_csv(out/'archived.csv',control)
    write_csv(out/'slowdown.csv',pre+middle+end)
    mismatch=[r['round'] for r,c in zip(pre,control)
              if (r['incumbent'],r['feasible'])!=(c['incumbent'],c['feasible'])]
    write(out/'verified.json',dict(instance=case,before=meta,slowdown=a1,recovered=a2,
          reference='result/ablation/rounds.csv',reference_final=control[-1]['incumbent'],
          pre_event_disagreements=mismatch,
          recovery_round=0 if a2['initial']<=meta['final'] else next(
              (r['round']-32 for r in end if r['incumbent']<=meta['final']),None)))
    print('Archived reference only. Pre-event discrepancies:',mismatch,flush=True)


def verify(out,case):
    """Read only compact results. Verify archived identity and each phase before reuse."""
    here=out/case
    protocol=read(here/'protocol.json')
    info=read(here/'verified.json')
    check(info['instance']==protocol['case']==case and protocol['resource']=='P37'
          and protocol['factor']==2 and protocol['places']==[2,17,34,36]
          and protocol['rounds_per_phase']==protocol['slots']==16,'different event protocol')
    for key,digest in input_hashes(case).items():
        check(protocol['files'][f'pn/nominal/{case}_{key}.txt']==digest,'nominal hash mismatch')
    ref=load_control(case)
    check(csv_rows(here/'archived.csv')==[{k:str(v) for k,v in r.items()} for r in ref]
          and info['reference_final']==ref[-1]['incumbent'],'archived comparison changed')
    rows=csv_rows(here/'slowdown.csv')
    check([int(r['round']) for r in rows]==list(range(1,49)),'missing or reordered rounds')
    report=dict(instance=case,reference_final=info['reference_final'],
                pre_event_mismatches=len(info['pre_event_disagreements']))
    previous=None
    for k,label in enumerate(PHASES):
        audit=read(here/label/'audit.json')
        cfg=read(here/label/'record_config.json')
        check(cfg['instance']==case and cfg['rounds']==cfg['slots']==16 and
              cfg['bootstrap_pool']==(384 if k==0 else 0) and cfg['update_every']==1 and
              cfg['bootstrap_epochs']==(3 if k==0 else 0),'wrong phase budget')
        check(audit==info[label] and audit['label']==label,'audit mismatch')
        transferred=read(here/label/'rechecked.json')
        check(len(transferred)==audit['replays'],'transfer count mismatch')
        if k:
            check(previous['policy_out']==audit['policy_in'] and
                  0<len(transferred)<=48 and min(v['current'] for v in transferred)==audit['initial']
                  and min(v['previous'] for v in transferred)==previous['final'],
                  'policy or schedule transfer mismatch')
        part=rows[k*16:(k+1)*16]
        current=audit['initial']
        for row in part:
            check(int(row['phase'])==k+1 and row['condition']==('slow' if k==1 else 'nominal') and
                  float(row['phase_start'])==audit['initial'] and int(row['proposals'])==16 and
                  0<=int(row['feasible'])<=16 and int(row['updated']) in (0,1) and
                  bool(row['round_best'])==(int(row['feasible'])>0),'bad round metrics')
            current=min(current,float(row['round_best'] or 'inf'))
            check(current==float(row['incumbent']),'round incumbent mismatch')
        check(current==audit['final'] and sum(int(v['updated']) for v in part)==audit['updates'],
              'phase totals disagree')
        report[label+'_initial']=audit['initial']
        report[label+'_final']=current
        report[label+'_updates']=audit['updates']
        report[label+'_feasible_pct']=round(100*sum(int(v['feasible']) for v in part)/256,3)
        report[label+'_improvement_pct']=round(100*(1-current/audit['initial']),3)
        previous=audit
    check(info['before']['fingerprint']==info['recovered']['fingerprint'] and
          info['slowdown']['fingerprint']!=info['before']['fingerprint'],'wrong PN sequence')
    mismatch=[int(r['round']) for r,c in zip(rows[:16],ref)
              if (float(r['incumbent']),int(r['feasible']))!=(c['incumbent'],c['feasible'])]
    check(info['pre_event_disagreements']==mismatch,'pre-event discrepancy audit mismatch')
    target=info['before']['final']
    recovery=0 if info['recovered']['initial']<=target else next(
        (int(r['round'])-32 for r in rows[32:] if float(r['incumbent'])<=target),None)
    check(recovery==info['recovery_round'],'recovery mismatch')
    report['rounds_to_recover']=recovery
    report['final_delta_pct']=round(100*(current/info['reference_final']-1),3)
    paired=[dict(instance=case,nominal_best=c['incumbent'],nominal_feasible=c['feasible'],**r)
            for r,c in zip(rows,ref)]
    return report,paired


def plot(folder,series):
    """One DAPO-style panel per lot. Break the affected line at each retiming."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    matplotlib.rcParams.update({'pdf.fonttype':42,'font.family':'sans-serif'})
    fig,axes=plt.subplots(1,len(series),squeeze=False,
                          figsize=(7 if len(series)==3 else 3.3125,2.08))
    fig.subplots_adjust(left=.08 if len(series)==3 else .158,right=.981,
                        bottom=.197,top=.732,wspace=.32)
    for ax,(case,(s,rows)) in zip(axes[0],series.items()):
        ref,=ax.plot(range(1,49),[r['nominal_best'] for r in rows],color='#5BBCCA',
                     lw=1.55,label='Nominal')
        for k in range(3):
            part=rows[16*k:16*(k+1)]
            line,=ax.plot([16*k+.5]+[int(r['round']) for r in part],
                          [float(part[0]['phase_start'])]+[float(r['incumbent']) for r in part],
                          color='#5B0DAD',lw=1.24,label='Slowdown')
        for x,c in [(16.5,'#5B0DAD'),(32.5,'#5BBCCA')]:
            ax.axvline(x,ls='--',color=c,lw=.95,alpha=.85)
        base=ax.axhline(s['before_final'],color='#3D78C2',ls='--',lw=.9,label='Pre-event best')
        ax.set(xlim=(0,49),xticks=[1,8,16,24,32,40,48])
        ax.set_title('('+', '.join(case.split('_')[-1])+')',fontsize=8.2,pad=4)
        ax.tick_params(direction='out',labelsize=7,length=2.6,pad=2)
    axes[0,0].set_ylabel('Makespan',fontsize=8,weight='bold',labelpad=2)
    fig.text(.53,.03,'Online round',ha='center',fontsize=8,weight='bold')
    fig.legend(handles=[line,ref,base],loc='upper center',ncol=3,fontsize=7.3,
               handlelength=1.75,handletextpad=.46,columnspacing=1.6,framealpha=.95)
    fig.savefig(folder/'processing_shift.pdf')
    fig.savefig(folder/'processing_shift.png',dpi=300)
    plt.close(fig)


def collect(out,series):
    dest=out/('publication' if len(series)==len(LOTS) else 'single_'+next(iter(series)))
    dest.mkdir(exist_ok=True)
    for case in series:
        for f in ['protocol.json','verified.json','archived.csv','slowdown.csv'] + [
                label+'/'+name for label in PHASES
                for name in ('audit.json','record_config.json','rechecked.json')]:
            target=dest/case/f
            target.parent.mkdir(exist_ok=True,parents=True)
            shutil.copyfile(out/case/f,target)
    write_csv(dest/'summary.csv',[s for s,rows in series.values()])
    write_csv(dest/'rounds.csv',[r for s,rows in series.values() for r in rows])
    plot(dest,series)
    print('Verified outputs:',dest,flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--model',default=os.environ.get('RSS_MODEL'))
    ap.add_argument('--lot',choices=LOTS,help='Only process this lot. Default: all three.')
    mode=ap.add_mutually_exclusive_group()
    mode.add_argument('--plot-only',action='store_true')
    mode.add_argument('--check-only',action='store_true')
    mode.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    args=ap.parse_args()
    args.out=args.out.resolve()
    os.environ['HF_HUB_OFFLINE']='1'
    os.environ['WANDB_MODE']='offline'
    if args.worker:
        check(args.lot in LOTS,'worker requires a lot')
        run(args,'Chen2011Big_'+args.lot)
        return
    lots=[args.lot] if args.lot else LOTS
    cases=['Chen2011Big_'+lot for lot in lots]
    # Check all archives before allocating a GPU, isolate each training process.
    series={}
    for case in cases:
        get_config(case)
        control=load_control(case)
        here=args.out/case
        print(case,'archived best',control[-1]['incumbent'],flush=True)
        if (here/'verified.json').is_file():
            series[case]=verify(args.out,case)
            print('Reusing verified run:',case,flush=True)
        else:
            check(not args.plot_only,f'Missing verified results: {here}')
            check(not here.exists(),f'Existing incomplete run preserved: {here}. Inspect before retrying.')
            validate_inputs(Path(os.environ['RSS_PN_ROOT'])/'PNfiles',case)
            check(args.model and Path(args.model).is_dir(),'Set RSS_MODEL to the local model directory')
    if args.check_only:
        print('Archives and inputs checked. No training started.')
        return
    for case in cases:
        if case not in series:
            subprocess.run([sys.executable,'-u',str(Path(__file__).resolve()),'--worker',
                            '--lot',case.split('_')[-1],'--out',str(args.out),
                            '--model',str(Path(args.model).resolve())],check=True,cwd=ROOT)
            series[case]=verify(args.out,case)
    collect(args.out,{case:series[case] for case in cases})


if __name__=='__main__':
    main()
