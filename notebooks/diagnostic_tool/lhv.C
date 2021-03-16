// Author      : Xiaohu SUN
// Email       : Xiaohu.Sun@cern.ch
// Date        : 2016-07-21
// Description : Calculate NLL value on a single process

#include <iostream>
#include <cstdio>
#include <string>
#include <vector>
#include "TFile.h"
#include "TGraph.h"
#include "RooWorkspace.h"
#include "RooRealVar.h"
#include "RooDataSet.h"
#include "RooMinimizer.h"
#include "RooStats/ModelConfig.h"
#include "RooFitResult.h"
#include "TROOT.h"
#include "main.h"
#include "log.h"

using namespace std;
using namespace RooFit;
using namespace RooStats;

RooFitResult* lhv(const char* name,
  const char* OutDir,
  const char* fname,
  const char* wsname,
  const char* mcname,
  const char* dname,
  double poiat,
  bool isUnconditional,
  const char* poinm,
  const char* preprocess){

  bool gVerbose = false;
  const char* gMinType = "Minuit2"; // OldMinuit Minuit Minuit2 GSLMultiMin GSLSimAn
  bool gOptConst = true; // constant term optimization
  bool gTimer = true; // do timer
  int gMinuitStrat = 1; // 0 1 2: fast intermediate expensive
  bool gPreHesse = false; // guide minimization find solution quicker
  bool gPostHesse = false; // hesse error (NLL parabolic case)
  bool gPostMinos = true; // minos error (all cases)
  long maxNFCN_HComb = 2500; // 2500*N_nuis; default 500*N_nuis

  // logging
  system(("mkdir -pv "+string(OutDir)).c_str());
  const char* logf = Form("%s/log_%s_mu%f.txt", OutDir, name, poiat );
  isUnconditional && (logf = Form("%s/log_%s_muhat.txt", OutDir, name ));
  freopen( logf, "w", stdout );
  // freopen( logf, "w", stderr );

  /////////////////////////////////////////////////////////

  // file ws mc data
  TFile f( fname );
  RooWorkspace* ws = (RooWorkspace*) f.Get( wsname );
  ModelConfig* mc = (ModelConfig*) ws->obj( mcname );
  RooDataSet* data = (RooDataSet*) ws->data( dname );
  RooAbsPdf* pdf = mc->GetPdf();
  RooRealVar* poi = 0;
  if( string(poinm) == "" ){
    poi = (RooRealVar*) mc->GetParametersOfInterest()->first();
  }else{
    poi = (RooRealVar*) ws->var(poinm);
  }
  poi->setConstant(0);

  // preprocess
  gROOT->ProcessLine( preprocess );

  // nll minuit
  RooAbsReal* nll = pdf->createNLL( *data );
  RooMinimizer m( *nll );
  m.setMinimizerType( gMinType);
  m.optimizeConst( gOptConst );
  m.setProfile( gTimer );
  m.setStrategy( gMinuitStrat );
  m.setVerbose( gVerbose );
  if( string(name) == "HComb" ) m.setMaxFunctionCalls( maxNFCN_HComb*(ws->allVars().getSize()) );

  // minimizing ...
  if( isUnconditional ){
    poi->setRange( -1000, 1000 );
  }else{
    poi->setRange( poiat-10, poiat+10 );
    poi->setVal( poiat );
    poi->setConstant( true );
  }
  gPreHesse && m.hesse(); // initial hesse
  m.migrad();
  ( isUnconditional || gPostHesse ) && m.hesse(); // hesse error; regardless weights, no correction
  ( isUnconditional || gPostMinos ) && m.minos( *poi ); // minos error

  // finalizing
  const char* resname = isUnconditional ? Form("%s_muhat", name) : Form("%s_mu%.4f", name, poiat );
  RooFitResult* res = m.save();
  poi->Print();
  f.Close();

  return res;

}

void mkLHCur(const char* ProjectName, const char* OutDir, const char* RootFileName,
    const char* WSName, const char* MCName, const char* DataName,
    double ScanLow, double ScanHigh, int NumPoints,
    const char* POIname, const char* PreProcess) {
/*
   Make likelihood curve by calling lhv()
   This function is rewrote in C from mkLHCur.py (https://gitlab.cern.ch/atlasHBSM/atlas-phys-higgs-dihiggs-combteam/inspection/-/blob/master/lhv/mkLHCur.py)
   */

    vector<double> grid, all_results;

    /* Unconditional fit */
    double nominalLH = lhv(ProjectName, OutDir, RootFileName, WSName, MCName, DataName, 0, true, POIname, PreProcess)->minNll();
    LOG(logINFO) << "Likelihood scan: point=" << 0 << " nominalLH="<<nominalLH;
    all_results.push_back(nominalLH);
    grid.push_back(0);

    double step = (ScanHigh - ScanLow) / (NumPoints - 1);
    for (int i=0; i<NumPoints; i++) {
        double point = ScanLow + i*step;
        if (fabs(point - 0) <= 1e-5) {
            // skip the point 0 since it has been calculated in the unconditional fit
            continue;
        }
        /* conditional fit */
        grid.push_back(point);
        double neg2LogLH = (lhv(ProjectName, OutDir, RootFileName, WSName, MCName, DataName, point, false, POIname, PreProcess)->minNll() - all_results[0]) * 2;
        LOG(logINFO) << "Likelihood scan: point=" << point << " neg2LogLH="<<neg2LogLH;
        all_results.push_back(neg2LogLH);
    }

    for (int i = 0; i < grid.size(); i++) {
        LOG(logINFO) << "Likelihood scan: point=" << grid[i] << " value="<<all_results[i];
    }

    /* Plot */
    system(("mkdir -pv "+string(OutDir)).c_str());
    TFile* savef = TFile::Open( Form("%s/%s_neg2LogLH.root", OutDir, ProjectName), "RECREATE" );
    TGraph *graph = new TGraph(grid.size() - 1, &grid[1], &all_results[1]); // Start from 1 to remove the unconditional fit
    graph->SetName("neg2LogLH");
    graph->Write();
    savef->Save();
    savef->Close();

}
