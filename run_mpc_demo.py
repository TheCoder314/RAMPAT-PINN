#!/usr/bin/env python3
import argparse, os, subprocess, sys
here = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--n', type=int, default=2, help='goal pairs')
ap.add_argument('--mission', default='cruise_turn', choices=['hover_gusts', 'hover_fastgust', 'transition', 'cruise_turn', 'hover_calm', 'cruise_level'])
a = ap.parse_args()
env = dict(os.environ, ARM_PY='.', OMP_NUM_THREADS=os.environ.get('OMP_NUM_THREADS', '2'))
cmd = [sys.executable, '-u', 'closed_loop_regime.py', '--model', os.path.join('..', 'models', 'ddpinn_flight_ms.pt'),
       '--n', str(a.n), '--T', '4', '--switch', '2', '--missions', a.mission,
       '--ctrl', 'pcc_open,pccimu_k0.8,v2_gn_h10_reg10_g50_fb30_tv30', '--out', os.path.join('..', 'mpc_demo_results.json')]
print('Running:', ' '.join(cmd[1:]), '\n(in src/; "v2_gn_h10_reg10_g50_fb30_tv30" is the final PINN-MPC)\n', flush=True)
sys.exit(subprocess.call(cmd, cwd=os.path.join(here, 'src'), env=env))
