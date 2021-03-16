#ifndef __FITCROSSCHECKFORLIMITS_H
#define __FITCROSSCHECKFORLIMITS_H
// C++
#include <iostream>
#include <fstream>
#include <sstream>
#include <algorithm>
#include <map>
#include <iomanip>
// Root
#include "TFile.h"
#include "TROOT.h"
#include "TSystem.h"
#include "TStyle.h"
#include "TLatex.h"
#include "TCanvas.h"
#include "TList.h"
#include "TMath.h"
#include "TH1.h"
#include "TH2.h"
#include "TF1.h"
#include "TGaxis.h"
#include "TTree.h"
#include "TLeaf.h"
#include "TMarker.h"
#include <vector>
#include <set> 
#include "TColor.h"
#include <TSystem.h>
#include "TString.h"
// RooFit
#include "RooWorkspace.h"
#include "RooRealVar.h"
#include "RooPlot.h"
#include "RooAbsData.h"
#include "RooHist.h"
#include "RooSimultaneous.h"
#include "RooCategory.h"
#include "RooFitResult.h"
#include "RooAbsData.h"
#include "RooRealSumPdf.h"
#include "Roo1DTable.h"
#include "RooConstVar.h"
#include "RooProduct.h"
#include "RooRandom.h"
#include "TStopwatch.h"
#include "RooNLLVar.h"
#include "RooMsgService.h"
#include "RooNLLVar.h"
// RooStat
#include "RooStats/ModelConfig.h"
using namespace std;
using namespace RooFit;
using namespace RooStats;
namespace LimitCrossCheck
{  

struct NPContainer{ 
  TString NPname; 
  double  NPvalue; 
  double  NPerrorHi;
  double  NPerrorLo;
  TString WhichFit;
};

  //Global functions
  void     PlotHistosBeforeFit(double nSigmaToVary, double mu);
  void     PlotMorphingControlPlots();
  void     PlotHistosAfterFitEachSubChannel(bool IsConditionnal , double mu);
  void     PlotHistosAfterFitGlobal(bool IsConditionnal , double mu);
  void     PlotsNuisanceParametersVSmu();
  void     PlotsStatisticalTest(double mu_pe, double mu_hyp);
  double   FindMuUpperLimit();
  void     PrintModelObservables();
  void     PrintNuisanceParameters();
  void     PrintAllParametersAndValues(RooArgSet para);
  void     PrintNumberOfEvents(RooAbsPdf *pdf);
  void     PrintSubChannels();
  void     PrintSuspiciousNPs();
  bool     IsSimultaneousPdfOK();
  bool     IsChannelNameOK();
  void     SetAllNuisanceParaToSigma(double Nsigma);
  void     SetAllStatErrorToSigma(double Nsigma);
  void     SetNuisanceParaToSigma(RooRealVar *var, double Nsigma);
  void     GetNominalValueNuisancePara();
  void     SetNominalValueNuisancePara();
  void     SetPOI(double mu);
  void     SetStyle();
  void     LegendStyle(TLegend* l);
  TCanvas* DrawShift(TString channel, TString var, TString comp, double mu, TH1* d, TH1* n, TH1* p1s, TH1* m1s);
  void PlotFitCrossChecks(const char* infile, const char* outputdir, const char* workspaceName, const char* modelConfigName, const char* runwithData, const char* ObsDataName, const char* massPoint, const char* plotMassPoint);

}
#endif // __FITCROSSCHECKFORLIMITS_H
