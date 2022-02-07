##################################################################################################
# Based on https://gitlab.cern.ch/atlas-physics/stat/tools/StatisticsTools
# Author: Alkaid Cheng
# Email: chi.lung.cheng@cern.ch
##################################################################################################
import os
import sys
from typing import List, Optional, Union, Dict, Set

import numpy as np
import pandas as pd

import ROOT

import quickstats
from quickstats import semistaticmethod
from quickstats.components import AbstractObject


class SignalModelling(AbstractObject):
    
    def __init__(self, verbosity:Optional[Union[int, str]]="INFO"):
        
        super().__init__(verbosity=verbosity)
        
        
    def custom_fit(self):
        RooFitResult* customFit(RooAbsPdf* model, RooAbsData& data, RooRealVar& var, const int &max_fit=3, const int& print_level=-1) {
            double vmin = var.getMin();
            double vmax = var.getMax();
            var.setRange("fitrange", vmin, vmax);

            std::cout << "Fit iteration: 1" << std::endl;
            RooFitResult* fit_result = model->fitTo(data, Range("fitrange"), Minos(kFALSE), Hesse(kTRUE), Save(), PrintLevel(print_level), RooFit::SumW2Error(true));

            if (max_fit < 2)
                return fit_result;

            std::cout << "Fit iteration: 2" << std::endl;
            fit_result = model->fitTo(data, Range("fitrange"), Minos(kFALSE), Hesse(kTRUE), Save(), PrintLevel(print_level), RooFit::SumW2Error(true));

            int fit_iteration = 2; // already fitted twice

            //Minuit documentation https://cds.cern.ch/record/2296388/files/minuit.pdf
            while (fit_iteration <= max_fit && !(fit_result->status() == 0 && (fit_result->covQual() == -1 || fit_result->covQual() == 3))) {
                fit_iteration++;
                double new_vmin = var.getRange("fitrange").first - 1;
                double new_vmax = var.getRange("fitrange").second + 1;

                std::cout << "Fit failed to converge, refitting with iteration=" << fit_iteration << std::endl;
                std::cout << "Configure fit range to : " << new_vmin << " - " << new_vmax << std::endl;
                var.setRange("fitrange", new_vmin, new_vmax);

                std::cout<< "Fit iteration: "<< fit_iteration << std::endl;
                fit_result = model->fitTo(data, Range("fitrange"), Minos(kFALSE), Hesse(kTRUE), Save(), PrintLevel(print_level), RooFit::SumW2Error(true));
            }
            return fit_result;
        }
    
    void get_shape_properties(const RooRealVar& var,TTree* tree, double &hist_pos_max, double &hist_pos_FWHM_low,
                                 double &hist_pos_FWHM_high, double &hist_sigma_effective, const std::string weight="total_weight"){
        int n_bins = var.numBins();
        double vmin = var.getMin();
        double vmax = var.getMax();
        std::string disc_name = var.GetName();
        if (disc_name == "m_yy")
            n_bins = (int)((vmax - vmin) / 1.);
        TH1D* hist_projection = new TH1D("hist_projection","hist_projection", n_bins, vmin, vmax);
        tree->Draw((disc_name + " >> hist_projection").c_str(), weight.c_str());

        // evaluate shape properties
        double hist_max = hist_projection->GetMaximum();
        int hist_bin_pos_max = hist_projection->GetMaximumBin();
        hist_pos_max = hist_projection->GetBinCenter(hist_bin_pos_max);
        hist_pos_FWHM_low = hist_projection->GetBinCenter(hist_projection->FindFirstBinAbove(0.5 * hist_max));
        hist_pos_FWHM_high = hist_projection->GetBinCenter(hist_projection->FindLastBinAbove(0.5 * hist_max));
        hist_sigma_effective = (hist_pos_FWHM_high - hist_pos_FWHM_low) / 2.355;
        delete hist_projection;
    }
    
    
    void Modelling_bbyy(TString xmlDir = "xml/config/v8/", bool binned = true, TString sig_name = "HH", TString selection = "XGBoost_btag77_Nominal_tightScore_LMass", TString path = "data", TString funct = "DSCB", TString tree_name = "CollectionTree", const int print_level = 0, const double xmin = 115, const double xmax = 135, const int max_fit = 3)
    {
        gROOT->SetBatch(kTRUE);
        ROOT::Math::MinimizerOptions::SetDefaultPrintLevel(print_level);
        RooMsgService::instance().getStream(1).removeTopic(RooFit::NumIntegration);
        RooMsgService::instance().getStream(1).removeTopic(RooFit::Fitting);
        RooMsgService::instance().getStream(1).removeTopic(RooFit::Minimization);
        RooMsgService::instance().getStream(1).removeTopic(RooFit::InputArguments);
        RooMsgService::instance().getStream(1).removeTopic(RooFit::Eval);
        RooMsgService::instance().setGlobalKillBelow(RooFit::ERROR);
        TH1::SetDefaultSumw2(kTRUE);
        gStyle->SetOptStat(11111);
        gStyle->SetOptFit(11111);
        system("mkdir -vp " + xmlDir + "/model");

        double totalSignal = 0;
        int n_param = 0;
        int n_bins = 0;
        int ndf = 0;

        // Set up signal files to run over  --------------------
        TString filePrefixName = path + "/";

        // Set up the categories for the fit --------------------                                                                                
        const TString categoryNames[] = { selection };
        //const TString categoryNames[] = {"LM_A", "LM_B", "HM_A", "HM_B"}; // JP
        const int nCat = sizeof(categoryNames) / sizeof(*categoryNames); // TODO: this is ugly, C! Should throw error if 0

        TString binningName;
        if (binned) binningName = "Binned";
        else binningName = "Unbinned";

        // Set up naming of output files -------------------
        // TODO: Change this so that it is more general than HH and H or sample name
        TString outputPrefix;
        //if (nSig == 11 || nSig == 3) { outputPrefix = "HH_and_H"; }
        //else if (nSig == 2) { outputPrefix = "ggF_and_VBF"; }
        //else if (nSig == 1) { outputPrefix = sigNames[0]; }
        //else outputPrefix = "Unknown";
        outputPrefix = sig_name;

        TString fitFunctions[] = { funct };//"DSCB","ExpGaussExp","Bukin","Exponential"};
        int nfitFunc = 1; //4; 

        // Do fit for the individual categories --------------------------------
        for (int icat = 0; icat < nCat; icat++) {

            TString categoryName = categoryNames[icat];
            TString histName = "sumHisto_m_yy_" + categoryNames[icat]; // to fit myy
            std::cout << "histName = " << histName << std::endl;
            // Tree for unbinned fit
            // Open data file and get the histogram we want
            TString fileName = path + "/" + sig_name + "_" + categoryNames[icat] + ".root"; // BUG IS HERE -unbinned fits  only use sigNames[0] because they build m_yy from this tree! -> One  should first hadd the processes.
            std::cout << "FileName = " << fileName << std::endl;
            TFile fTree(fileName);
            std::cout << "FileName = " << tree_name << std::endl;
            TTree* tree = (TTree*)fTree.Get(tree_name);
            std::cout << "tree name = " << tree->GetName() << std::endl;
            //  MassInc->Draw();

            // Declare observable x
            RooRealVar x("x", "x", xmin, xmax); // for binned fit 
            RooRealVar m_yy("m_yy", "m_yy", xmin, xmax); // for unbinned fit 
            RooRealVar weight("weight", "weight", -1000, 1000); // for unbinned fit 
            RooRealVar SF("SF", "SF", -1000, 1000); // for unbinned fit
            RooRealVar total_weight("total_weight", "total_weight", -1000, 1000); // for unbinned fit

            // Create a binned dataset that imports contents of TH1 and associates its contents to observable 'x'
            RooDataSet  ds("m_yy", "m_yy", tree, RooArgSet(m_yy, total_weight), "", "total_weight"); // for unbinned fit
            ds.Print();

            /*for (int i=0 ; i<ds.numEntries() ; i++) {
                 ds.get(i) ;
                 std::cout<< " weights = " << ds.weight() << ", fileName= " << fileName<< endl ;
                 std::cout<< " weights no Weights = " << ds_noWeights.weight() << endl ;
            }*/

            // Crystal Ball Components
            const int NPAR_DSCB = 6;
            /* 
            // Old default values
            RooRealVar CB_mean("CB_mean", "mean of CB", 124.5, 123., 126.) ;
            RooRealVar CB_sigma("CB_sigma", "sigma of CB", 2.5, 0.5, 8.0) ;
            RooRealVar CB_alphaLo("CB_alphaLo", "alpha of CB", 1.8, 0., 5.) ;
            RooRealVar CB_alphaHi("CB_alphaHi", "alpha of CB", 1.8, 0., 5.) ;
            RooRealVar CB_nLo("CB_nLo", "n of CB", 3, 0, 100);
            RooRealVar CB_nHi("CB_nHi", "n of CB", 10, 0, 100);
            */
            // New default values from Marc
            double hist_pos_max = 0;
            double hist_pos_FWHM_low = 0;
            double hist_pos_FWHM_high = 0;
            double hist_sigma_effective = 0;
            get_shape_properties(m_yy, tree, hist_pos_max, hist_pos_FWHM_low, hist_pos_FWHM_high, hist_sigma_effective, "total_weight");

            RooRealVar CB_mean("CB_mean", "mean of CB", hist_pos_max, hist_pos_FWHM_low, hist_pos_FWHM_high);
            RooRealVar CB_sigma("CB_sigma", "sigma of CB", hist_sigma_effective, 0., 5*hist_sigma_effective);
            RooRealVar CB_alphaLo("CB_alphaLo", "alpha of CB", 1, 0., 5.);
            RooRealVar CB_alphaHi("CB_alphaHi", "alpha of CB", 1, 0., 5.);
            RooRealVar CB_nLo("CB_nLo", "n of CB", 10, 0, 200);
            RooRealVar CB_nHi("CB_nHi", "n of CB", 10, 0, 200);
            RooTwoSidedCBShape* sig_DSCB;
            RooTwoSidedCBShape sig_DSCB_histo("cb1", "Signal Component 2", x, CB_mean, CB_sigma, CB_alphaLo, CB_nLo, CB_alphaHi, CB_nHi);
            RooTwoSidedCBShape sig_DSCB_tree("cb1", "Signal Component 2", m_yy, CB_mean, CB_sigma, CB_alphaLo, CB_nLo, CB_alphaHi, CB_nHi);
            RooRealVar* varInName_DSCB[NPAR_DSCB] = { &CB_alphaLo, &CB_mean, &CB_nLo, &CB_sigma, &CB_alphaHi, &CB_nHi };
            TString varOutName_DSCB[NPAR_DSCB] = { "alphaCBLo_" + sig_name + "_myy", "meanNom_" + sig_name + "_myy", "nCBLo_" + sig_name + "_myy", "sigmaCBNom_" + sig_name + "_myy", "alphaCBHi_" + sig_name + "_myy", "nCBHi_" + sig_name + "_myy" };

            sig_DSCB = &sig_DSCB_tree;

            // ExpGaussExp Components
            const int NPAR_EGE = 4;
            RooRealVar EGE_mean("EGE_mean", "mean of EGE", 124.5, 123., 126.);
            RooRealVar EGE_sigma("EGE_sigma", "sigma of EGE", 2.5, 0.5, 8.0);
            RooRealVar EGE_kLo("EGE_kLo", "kLow of EGE", 2.5, 0.01, 10.0);
            RooRealVar EGE_kHi("EGE_kHi", "kHigh of EGE", 2.4, 0.01, 10.0);
            RooExpGaussExpShape* sig_EGE;
            RooExpGaussExpShape sig_EGE_histo("EGE1", "Signal Component EGE", x, EGE_mean, EGE_sigma, EGE_kLo, EGE_kHi);
            RooExpGaussExpShape sig_EGE_tree("EGE1", "Signal Component EGE", m_yy, EGE_mean, EGE_sigma, EGE_kLo, EGE_kHi);
            RooRealVar* varInName_EGE[NPAR_EGE] = { &EGE_mean, &EGE_sigma, &EGE_kLo, &EGE_kHi };
            TString varOutName_EGE[NPAR_EGE] = { "EGE_mean_" + sig_name + "_myy", "EGE_sigma_" + sig_name + "_myy", "EGE_kLo_" + sig_name + "_myy", "EGE_kHi_" + sig_name + "_myy" };

            if (binned) sig_EGE = &sig_EGE_histo;
            else sig_EGE = &sig_EGE_tree;

            //Bukin - The RooBukinPdf implements the NovosibirskA function, Credits May 26, 2003. A.Bukin, Budker INP, Novosibirsk
            //The following seem to be good starting point parameters for myy
            const int NPAR_BUKIN = 5;
            RooRealVar Bukin_Xp("Bukin_Xp", "The peak position", 124.5, 120, 130);
            RooRealVar Bukin_sigp("Bukin_sigp", "The peak width as FWHM divided by 2*sqrt(2*log(2))=2.35", 0.5, 0.01, 2.0);
            RooRealVar Bukin_xi("Bukin_xi", "Peak asymmetry", 0.0, -1, 1);
            RooRealVar Bukin_rho1("Bukin_rho1", "Left Tail", -0.1, -1.0, 0.0);
            RooRealVar Bukin_rho2("Bukin_rho2", "Right Tail", 0.0, 0.0, 1.0);
            RooBukinPdf* sig_Bukin;
            RooBukinPdf sig_Bukin_histo("Bukin1", "Signal Component Bukin", x, Bukin_Xp, Bukin_sigp, Bukin_xi, Bukin_rho1, Bukin_rho2);
            RooBukinPdf sig_Bukin_tree("Bukin1", "Signal Component Bukin", m_yy, Bukin_Xp, Bukin_sigp, Bukin_xi, Bukin_rho1, Bukin_rho2);
            RooRealVar* varInName_Bukin[NPAR_BUKIN] = { &Bukin_Xp, &Bukin_sigp, &Bukin_xi, &Bukin_rho1, &Bukin_rho2 };
            TString varOutName_Bukin[NPAR_BUKIN] = { "Bukin_Xp_" + sig_name + "_myy", "Bukin_sigp_" + sig_name + "_myy", "Bukin_xi_" + sig_name + "_myy", "Bukin_rho1_" + sig_name + "_myy", "Bukin_rho2_" + sig_name + "_myy" };

            if (binned) sig_Bukin = &sig_Bukin_histo;
            else sig_Bukin = &sig_Bukin_tree;


            //Exponential components \mathrm{RooExponential}(x, c) = \mathcal{N} \cdot \exp(c\cdot x), where \f$ \mathcal{N} \f$ is a normalisation constant that depends on the range and values of the arguments
            const int NPAR_EXP = 1;
            RooRealVar Exp_c("Exp_c", "Exp_c", 1, -10, 10);
            RooExponential* sig_Exp;
            RooExponential sig_Exp_histo("Exp", "Exp", x, Exp_c);
            RooExponential sig_Exp_tree("Exp", "Exp", m_yy, Exp_c);
            RooRealVar* varInName_Exp[NPAR_BUKIN] = { &Exp_c };
            TString varOutName_Exp[NPAR_BUKIN] = { "Exp_c_" + sig_name + "_myy" };

            if (binned) sig_Exp = &sig_Exp_histo;
            else sig_Exp = &sig_Exp_tree;

            int NPAR_XML;

            // Loop over our fittings functions ------------------------------------
            for (int ifitFunc = 0; ifitFunc < nfitFunc; ifitFunc++) {


                // Get the name of the fitting function used (to put on plot)
                TString fitFunctionName = fitFunctions[ifitFunc];
                cout << fitFunctionName << endl;

                RooFitResult* fitr;
                // Fit signal PDF to Data
                // There HAS to be a better way to do this for the multiple functions, running into problems with different classes for sig
                if (fitFunctionName == "DSCB") {
                    NPAR_XML = NPAR_DSCB;
                    fitr = customFit(sig_DSCB, ds, m_yy, max_fit);
                    sig_DSCB->Print();
                    fitr->Print("v");
                    n_param = fitr->floatParsFinal().getSize() + 1; // + 1 is there to account for the normalization that is done internally in RootFit, I am not explicitely floating it
                }
                else if (fitFunctionName == "ExpGaussExp") {
                    NPAR_XML = NPAR_EGE;
                    fitr = customFit(sig_EGE, ds, m_yy, max_fit);  
                    sig_EGE->Print();
                    fitr->Print("v");
                    n_param = fitr->floatParsFinal().getSize() + 1; // + 1 is there to account for the normalization that is done internally in RootFit, I am not explicitely floating it
                }
                else if (fitFunctionName == "Bukin") {
                    NPAR_XML = NPAR_BUKIN;
                    fitr = customFit(sig_Bukin, ds, m_yy, max_fit);
                    sig_Bukin->Print();
                    fitr->Print("v");
                    n_param = fitr->floatParsFinal().getSize() + 1; // + 1 is there to account for the normalization that is done internally in RootFit, I am not explicitely floating it
                }
                else if (fitFunctionName == "Exponential") {
                    NPAR_XML = NPAR_EXP;
                    fitr = customFit(sig_Exp, ds, m_yy, max_fit);
                    sig_Exp->Print();
                    fitr->Print("v");
                    n_param = fitr->floatParsFinal().getSize() + 1; // + 1 is there to account for the normalization that is done internally in RootFit, I am not explicitely floating it
                }

                // Plot Fit results
                RooPlot* xframe;
                xframe = m_yy.frame(Title("Fit " + outputPrefix + " " + categoryNames[icat] + " " + fitFunctionName));
                ds.plotOn(xframe, MarkerColor(kBlack), DataError(RooAbsData::SumW2));
                if (fitFunctionName == "DSCB") { // TODO: Again, has to be a better way 
                    sig_DSCB->plotOn(xframe, LineColor(kTeal + 3));
                    sig_DSCB->paramOn(xframe, Format("NEA"));
                    xframe->getAttText()->SetTextSize(0.02);
                }
                else if (fitFunctionName == "ExpGaussExp") {
                    sig_EGE->plotOn(xframe, LineColor(kRed + 1));
                    sig_EGE->paramOn(xframe, Format("NEA"));
                    xframe->getAttText()->SetTextSize(0.02);
                }
                else if (fitFunctionName == "Bukin") {
                    sig_Bukin->plotOn(xframe, LineColor(kBlue + 1));
                    sig_Bukin->paramOn(xframe, Format("NEA"));
                    xframe->getAttText()->SetTextSize(0.02);
                }
                else if (fitFunctionName == "Exponential") {
                    sig_Exp->plotOn(xframe, LineColor(800));
                    sig_Exp->paramOn(xframe, Format("NEA"));
                    xframe->getAttText()->SetTextSize(0.02);
                }

                //the chi2 calculation has to be fixed for unbinned fits
                ndf = n_bins - n_param;
                double signalchi_red = xframe->chiSquare(n_param);
                double signalchi = signalchi_red * ndf;
                double p_value = TMath::Prob(signalchi, ndf);
                cout << "chi^2/ndf = " << signalchi_red << ", Number of Floating Parameters + Normalization = " << n_param << ", Number of bins = " << n_bins << ", ndf = " << ndf << ", chi^2 = " << signalchi << ", p_value = " << p_value << endl;
    