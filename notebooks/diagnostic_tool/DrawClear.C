#include "TFile.h"
#include "TLatex.h"
#include "TCanvas.h"
#include "TPad.h"
#include "TSystem.h"

#include "AtlasStyle.h"
#include "AtlasUtils.h"
#include "AtlasLabels.h"
#include <iostream>
#include "main.h"

using namespace std;


void DrawClear( const char* mass, int whichpad, const char* outDir, const char* channel, const char* model, const char* massPoint)
{
  const char* fname = Form("./%s/FitCrossChecks.root", outDir, mass);

  TFile f(fname);
  TCanvas* C = ((TCanvas*)f.Get("PlotsAfterGlobalFit/unconditionnal/can_NuisPara_GlobalFit_unconditionnal_mu0"));

  TPad* pad;
  TString OutputDir = Form("./%s/Correlation/results_%s/plots", outDir, mass);
  gSystem->Exec("mkdir -p " + OutputDir);

  // pull plots
  if ( whichpad == 1 ) { 
    pad = (TPad*) C->GetPad(whichpad+1);
    pad->SetPad(0,0,1,1);
    pad->SetBottomMargin(0.25);
    pad->SetTicky(0);
    C->SetCanvasSize(1300, 800);
    C->Draw();
    cout << "W " << C->GetWw() << " , " << C->GetWh() << " H " << endl;

    ATLASLabel(0.15, 0.83, "Work in Progress", 1);

    TLatex l;
    l.SetNDC();
    l.SetTextSize(0.04);
    l.SetTextFont(42);
    l.DrawLatex(0.15, 0.83-0.12, Form("%s, %s, %s", channel, model, massPoint));

    TLatex L;
    L.SetNDC();
    L.SetTextSize(0.04);
    L.SetTextFont(42);
    L.DrawLatex(0.15, 0.83-0.05, "#sqrt{s} = 13 TeV,  36.1 fb^{-1}");

  
    C->Update();
    C->SaveAs( OutputDir + Form("/nuicheck-%s.eps", mass) );
    C->SaveAs( OutputDir + Form("/nuicheck-%s.root", mass) );
  }
  
  // correlation matrix
  if ( whichpad == 2 ) {
    pad = (TPad*) C->GetPad(whichpad-1);
    pad->SetPad(0,0,1,1);
    pad->SetBottomMargin(0.25);
    C->SetCanvasSize(1300, 1300);
    C->Draw();
    delete C->GetPad(whichpad);
    cout << "W " << C->GetWw() << " , " << C->GetWh() << " H " << endl;

    pad->SetBottomMargin(0.25);  
    pad->SetLeftMargin(0.2);

    ATLASLabel(0.55, 0.83, "Work in Progress", 1);

    TLatex l;
    l.SetNDC();
    l.SetTextSize(0.04);
    l.SetTextFont(42);
    l.DrawLatex(0.55, 0.83-0.06, Form("%s, %s, %s", channel, model, massPoint));

    TLatex L;
    L.SetNDC();
    L.SetTextSize(0.04);
    L.SetTextFont(42);
    L.DrawLatex(0.3, 0.83-0.06, "#sqrt{s} = 13 TeV,  36.1 fb^{-1}");
  
    C->Update();
    C->SaveAs( OutputDir + Form("/correlation-%s.eps", mass) );
    C->SaveAs( OutputDir + Form("/correlation-%s.root", mass) );
  }

  return;
}
