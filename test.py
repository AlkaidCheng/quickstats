import os
base_path = "/afs/cern.ch/work/c/chlcheng/Repository/hh_combination_fw/output/combined/spin0/A-bbbb_bbtautau_bbyy-nocorr/"
#base_path = "/afs/cern.ch/work/c/chlcheng/Repository/hh_combination_fw/input/bbyy/nonres/"
filename = os.path.join(base_path, "600.root")
filename = '/afs/cern.ch/user/z/zhangr/public/hhcomb/v140invfb_20210531_obs/rescaled/spin0/bbbb/1400_with_Asimov_POI_0_NP_fit.root'
from quickstats.components import AsymptoticsCLs
asymptotic_cls = AsymptoticsCLs(filename, "xsec_br", blind=True)
asymptotic_cls.evaluate_limits()
