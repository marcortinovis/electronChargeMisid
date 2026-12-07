#!/bin/bash
source /cvmfs/sft.cern.ch/lcg/views/LCG_109a/x86_64-el9-gcc13-opt/setup.sh
cd /afs/cern.ch/user/m/mcortino/private/ANALYSIS/electronChargeMisid
source setup.sh 
python3 /afs/cern.ch/user/m/mcortino/private/ANALYSIS/electronChargeMisid/rate_from_data.py "$@"
