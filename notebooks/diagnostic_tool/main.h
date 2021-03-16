#ifndef MAIN_H_
#define MAIN_H_

#include <string>
#include "RooFitResult.h"

using namespace std;

void runPulls(const char* inFileName,
        const char* outDir = "./NPranking",
        const char* poiName = "SigXsecOverSM_HWW",
        const char* wsName = "combined",
        const char* modelConfigName = "ModelConfig",
        const char* dataName = "asimovData_1",
        const char* folder = "test",
        const char* variable = NULL,
        bool useMinos = true,
        double precision = 0.005,
        string loglevel = "DEBUG");

void runBreakdown(string inFileName, string wsName          = "combined",
        string outDir = "./NPranking",
        string modelConfigName = "ModelConfig",
        string dataName        = "asimovData_1",
        string poiName         = "SigXsecOverSM_HWW",
        string xmlName         = "config/HSG3_muhat_breakdown.xml",
        string technique       = "add",
        string catecory2eval   = "total",
        double precision       = 0.005,
        double corrCutoff      = 0.0,
        string folder          = "combined", //Change this to get the right folder name to make in root-files
        string loglevel        = "DEBUG");

void drawPlot_pulls(string mass = "125", string set_outDir = "NPranking", string cardName = "hhcombination", bool remakeAscii = 0, string datasetName = "", string channelName = "", string overlayCard="");

int main(int argc, const char* argv[]);


void DrawClear( const char* mass, int whichpad, const char* outDir, const char* channel = "", const char* model = "", const char* massPoint = "");
int pull_and_correlation(int argc, const char* argv[]);

RooFitResult* lhv(const char* name,
        const char* OutDir,
        const char* fname,
        const char* wsname,
        const char* mcname,
        const char* dname,
        double poiat,
        bool isUnconditional = false,
        const char* poinm = "",
        const char* preprocess = "" );

void mkLHCur(const char* ProjectName, const char* OutDir, const char* RootFileName,
        const char* WSName, const char* MCName, const char* DataName,
        double ScanLow, double ScanHigh, int NumPoints,
        const char* POIname, const char* PreProcess);

#endif
