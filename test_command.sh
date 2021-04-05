quickstats run_pulls -i /afs/cern.ch/work/a/alwang/public/forAlkaid/yybb_with_syst_v4/WS-yybb-nonresonant_BDT_h026_v4_param.root --data combData --poi mu_XS_HH  --strategy 2 --eps 0.001 --precision 0.001 --outdir pulls --parallel 6
quickstats plot_pulls -i './pulls' --poi mu_XS_HH -n 20 --scale_theta 1.5 --scale_poi 3.0 --label "LHC Run 2"
#quickstats run_pulls -i ~zhangr/public/hhcomb/800_with_Asimov_POI_0_NP_fit.root --data combData --poi xsec_br --strategy 2 --eps 0.001 --precision 0.001  --outdir pulls/bbbb --parallel 6


# non resonant HH combination
#quickstats run_pulls -i /afs/cern.ch/work/c/chlcheng/Repository/hh_combination_fw/output/combined/nonres/A-bbbb_bbtautau_bbyy-nocorr/0_with_Asimov_POI_0_NP_fit.root --data combData --poi xsec_br  --strategy 2 --eps 0.001 --precision 0.001 --outdir pulls --parallel 12
#quickstats plot_pulls -i './pulls' --poi xsec_br -n 20 --scale_theta 15.0 --scale_poi 15.0 --label "LHC Run 2"

# non resonant bbyy blinded
#quickstats run_pulls -i /afs/cern.ch/work/c/chlcheng/Repository/hh_combination_fw/inputs/nonres/bbyy/0.root --data asimovData_HH_kl1p0 --poi mu_XS_HH  --strategy 2 --eps 0.001 --precision 0.001 --outdir pulls --parallel 12
#quickstats plot_pulls -i './pulls' --poi mu_XS_HH -n 20 --scale_theta 1.5 --scale_poi 3.0 --label "LHC Run 2"


# non resonant bbbb blinded
#quickstats run_pulls -i /afs/cern.ch/work/c/chlcheng/Repository/hh_combination_fw/inputs/nonres/bbbb/0.root --workspace w --data asimovData --poi mu  --strategy 2 --eps 0.001 --precision 0.001 --outdir pulls --parallel 12
#quickstats plot_pulls -i './pulls' --poi mu -n 20 --scale_theta 1.5 --scale_poi 3.0 --label "LHC Run 2"

# non resonant bbtautau blinded
#quickstats run_pulls -i /afs/cern.ch/work/c/chlcheng/Repository/hh_combination_fw/inputs/nonres/bbtautau/0.root --workspace combined --data asimovData --poi SigXsecOverSM  --strategy 2 --eps 0.001 --precision 0.001 --outdir pulls --parallel 12
#quickstats plot_pulls -i './pulls' --poi SigXsecOverSM -n 20 --scale_theta 1.5 --scale_poi 3.0 --label "LHC Run 2"