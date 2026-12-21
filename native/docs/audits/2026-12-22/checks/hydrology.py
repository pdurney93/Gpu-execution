"""Independent small analytical checks for the native dw executable. Run with Python and NumPy."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np


def invoke(command):
    run = subprocess.run(command, text=True, capture_output=True, check=False)
    if run.returncode:
        return {"error": run.stderr.strip()}
    return json.loads(run.stdout)


def initial_state(n, depth, head):
    return dict(time_s=0., surface_depth_m=[depth]*n, groundwater_head_m=[head]*n,
                flood_concentration=[0.]*n, richards_concentration=[0.]*n,
                groundwater_concentration=[0.]*n)


def aquifer(top):
    return dict(top_m=top, bottom_m=[0.]*len(top), specific_yield=0.25,
                conductivity_m_day=[1.]*len(top), boundaries=[])


def slope(binary, device, work):
    model = dict(grid=dict(cols=2, rows=1, dx_m=1.), dt_s=3600.,
                 bed_m=[2.5,2.6], manning_n=[.035,.035], rain_m_s=[0.,0.],
                 infiltration_m_s=[0.,0.], rain_concentration=0., contact=[False,False],
                 soil=dict(dz_m=[.5], theta_r=.05, theta_s=.45, alpha_per_m=1.25, n=1.8, ks_m_s=1.e-5),
                 aquifer=aquifer([2.,2.1]), state=initial_state(2,0.,1.6),
                 surface_discharge_m2_s=[0.]*4, soil_pressure_head_m=[-.65,-.75])
    source = work / 'slope.json'
    result = work / 'step.json'
    source.write_text(json.dumps(model))
    report = invoke([binary, 'catchment','--input',source,'--steps','1','--device',device,'--output',result])
    if 'error' in report:
        return report
    fields = json.loads(result.read_text())
    return dict(expected_psi_m=model['soil_pressure_head_m'], psi_m=fields['soil_pressure_head_m'],
                heads_m=fields['state']['groundwater_head_m'], closure_m3=report['max_water_error_m3'])


def contact(binary, device, work, depth):
    zero = dict(net_m3=[0.,0.])
    surface = dict(bed_m=[2.],contact=[True],predictor_depth_m=[depth],rain_m3=[0.],
                   rain_concentration=0.,x=zero,y=zero)
    soil = dict(refinement=1,dz_m=[.5],theta_start=[.2],theta_end=[.2],x=zero,y=zero,z=zero)
    model = dict(grid=dict(rows=1,cols=1,dx_m=1.),aquifer=aquifer([2.]),
                 state=initial_state(1,depth,1.9),packet=dict(start_s=0.,end_s=86400.,surface=surface,soil=soil))
    source = work / 'contact.json'
    source.write_text(json.dumps(model))
    report = invoke([binary,'couple','--input',source,'--device',device])
    return dict(start_m=depth, expected_end_m=max(0.,depth-.025),
                observed=report.get('error',report.get('state',{}).get('surface_depth_m')))


def time_mean(binary, device, work):
    source = work / 'strip.npz'
    periods = np.array([1.,9.])
    ones = np.ones((1,3))
    np.savez(source,nx=np.int32(3),ny=np.int32(1),n_periods=np.int32(2),dx=1.,dt_days=periods,
             sy=.2,ss=.01,recharge_rates=[.01,0.],initial_head=5.*ones,active=ones.astype(np.int32),
             bc_mask=np.array([[1,0,1]],np.int32),bc_values=5.*ones,bottom=0.*ones,top=5.*ones,
             k_field=ones,formulation='unconfined')
    report = invoke([binary,source,'--device',device,'--hclose','1e-6'])
    if 'error' in report:
        return report
    rates = [p['inflow'] for p in report['periods']]
    return dict(rates=rates, reported=report['mean_inflow'], expected=float(np.average(rates,weights=periods)))


def audit(binary, device):
    with tempfile.TemporaryDirectory() as name:
        work = Path(name)
        rows = dict(device=device, hydrostatic=slope(binary,device,work),
                    contact=[contact(binary,device,work,s) for s in (.024,.025,.026,.1)],
                    time_mean=time_mean(binary,device,work))
        print(json.dumps(rows,indent=2))


if __name__ == '__main__':
    audit(sys.argv[1],sys.argv[2] if len(sys.argv)>2 else 'cpu')
