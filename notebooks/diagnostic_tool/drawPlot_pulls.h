#ifndef __DRAWPLOT_PULLS_H
#define __DRAWPLOT_PULLS_H

#include "fileHolder.h"
#include "TPad.h"
#include "TCanvas.h"
#include "TGraphAsymmErrors.h"
#include "TLegend.h"

using namespace std;

void drawPlot_pulls2(string cardName, string mass, TCanvas* c1, TPad* pad1, TPad* pad2);
void ROOT2Ascii(string folder);
void loadFile(const char* fileName, int cols, fileHolder file);
vector<string> getLabel(const char* fileName, int nrPars);
void drawPlot(string cardName, int nrCols, fileHolder& numbers);
TLegend* makeLeg();
TGraphAsymmErrors* makeGraphErr(string title, int n, double* x_ary, double* central, double* cenlo, double* cenhi, double* errlo, double* errhi);
double* getAry(vector<double> numbers);
void applyOverlay(string in, string& out, string suf);
void computeFlags(string cardName);
void save(string baseName, string type, TCanvas* c1);

#endif // __DRAWPLOT_PULLS_H
