#!/usr/bin/env python3
import numpy as np

# ---- geometry
LENGTH = 0.75                 
N_SEC = 3                    
SEC_LEN = LENGTH / N_SEC      
ROD_DIAMETER = 0.005          
RAD = ROD_DIAMETER / 2
TENDON_PITCH = 0.0324         
DISKS_PER_SEC = 8
DISK_MASS = 0.005             

# ---- material
E_NITI = 70e9                 
RHO_NITI = 6450.0            

AREA = np.pi * RAD ** 2
I_AREA = np.pi * RAD ** 4 / 4
EI = E_NITI * I_AREA                                   

MASS_ROD = RHO_NITI * AREA * LENGTH                   
MASS_DISKS = N_SEC * DISKS_PER_SEC * DISK_MASS         
MASS_TOTAL = MASS_ROD + MASS_DISKS                     
MPL = MASS_TOTAL / LENGTH                             

DENSITY_EFF = MPL / AREA

# ---- actuation 
TENDON_BREAK = 1500.0        
SAFETY_FACTOR = 2.0
TAU_MAX = TENDON_BREAK / SAFETY_FACTOR                 

BEND_DEG = 40.0             
KAP_MAX = np.radians(BEND_DEG) / SEC_LEN              
TAU_BEND = KAP_MAX * EI / TENDON_PITCH

PAYLOAD = 2.25              
G = 9.81


def summary():
    m_hold = PAYLOAD * G * LENGTH + MPL * G * LENGTH ** 2 / 2
    tau_hold = m_hold / TENDON_PITCH
    w1 = 3.516 / LENGTH ** 2 * np.sqrt(EI / MPL)
    period = 2 * np.pi / w1
    print(f"EI            {EI:8.3f} N.m^2")
    print(f"arm mass      {MASS_TOTAL*1000:8.0f} g  (rod {MASS_ROD*1000:.0f} + "
          f"disks {MASS_DISKS*1000:.0f})")
    print(f"bend target   {BEND_DEG:8.1f} deg/section -> kappa_max {KAP_MAX:.2f} 1/m")
    print(f"  bending     {TAU_BEND:8.0f} N")
    print(f"  holding     {tau_hold:8.0f} N  ({PAYLOAD} kg at full extension)")
    print(f"  TOTAL       {TAU_BEND+tau_hold:8.0f} N  vs working load {TAU_MAX:.0f} N"
          f"  -> {'OK' if TAU_BEND+tau_hold <= TAU_MAX else 'OVER BUDGET'}")
    print(f"swing mode    {w1:8.2f} rad/s -> period {period*1000:.0f} ms")
    print(f"MPC horizon   need ~{period/3*1000:.0f} ms of look-ahead")
    print(f"              at TS=2 ms that is N ~ {int(period/3/0.002)} steps ")


if __name__ == "__main__":
    summary()
