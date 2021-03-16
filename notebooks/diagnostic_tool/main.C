#include <string>
#include "main.h"
#include "FitCrossCheckForLimits.h"
#include "log.h"

using namespace std;

struct Config {
    /* Default to bbtautau */

    // Common
    string JobType = "";
    string PathToWS = "../../../../output/v140invfb_v01/rescaled/spin0/bbtautau/";
    string RootFileName = "800_with_Asimov_POI_0_NP_nom.root";
    string WSName = "combWS";
    string MCName = "ModelConfig";
    string DataSetName = "asimovData_POI_0_NP_nom";
    string OutDir = "./Output";


    // NPranking
    string ChannelName = "bbtt";
    string MassPoint = "800";
    string POIName = "xsec_br";
    string DataSetType = "asimov";
    string LegendMP = "spin-0, 800 GeV";
    string LegendName = "bb#tau#tau";

    // Pull
    string ObsData = "";
    string PlotMassPoint = "bbbb_spin0_800_asimov";

    // LHscan
    string ProjectName = "bbbb";
    string DataName = "asimovData";
    double ScanLow = -1;
    double ScanHigh = 1;
    double NumPoints = 5;
    string POIname = "";
    string PreProcess = "";
};

vector<Config> readConfigFile(const string& configFileName) {
    /* Retrieve variable names from config file. */
    ifstream configStream(configFileName);
    LOG(logINFO) << "Retrieving configuration from " << configFileName;

    string name, value;
    string configline; // line content holder
    vector<Config> configurations;
    Config configuration;
    bool firstJob = true;
    while (getline(configStream, configline)) {
        if (configline.empty() || configline[0] == '#')
            continue;
        istringstream sstr(configline);
        sstr >> name >> std::quoted(value);

        /* Turn switch on which job to config */
        if (name.find("Job") != -1) {
            if (! firstJob) {
                configurations.push_back(configuration); // Second time seeing "Job", push the previous job
            }
            firstJob = false;
            configuration.JobType = value;
        }

        else if (name.find("PathToWS") != -1) {
            configuration.PathToWS = value;
        }
        else if (name.find("RootFileName") != -1) {
            configuration.RootFileName = value;
        }
        else if (name.find("WSName") != -1) {
            configuration.WSName = value;
        }
        else if (name.find("MCName") != -1) {
            configuration.MCName = value;
        }
        else if (name.find("DataSetName") != -1) {
            configuration.DataSetName = value;
        }

        else if (name.find("ChannelName") != -1) {
            configuration.ChannelName = value;
        }
        else if (name.find("MassPoint") != -1) {
            configuration.MassPoint = value;
        }
        else if (name.find("POIName") != -1) {
            configuration.POIName = value;
        }
        else if (name.find("DataSetType") != -1) {
            configuration.DataSetType = value;
        }
        else if (name.find("LegendMP") != -1) {
            configuration.LegendMP = value;
        }
        else if (name.find("LegendName") != -1) {
            configuration.LegendName = value;
        }

        else if (name.find("OutDir") != -1) {
            configuration.OutDir = value;
        }
        else if (name.find("ObsData") != -1) {
            configuration.ObsData = value;
        }
        else if (name.find("PlotMassPoint") != -1) {
            configuration.PlotMassPoint = value;
        }

        else if (name.find("ProjectName") != -1) {
            configuration.ProjectName = value;
        }
        else if (name.find("WSName") != -1) {
            configuration.WSName = value;
        }
        else if (name.find("DataName") != -1) {
            configuration.DataName = value;
        }
        else if (name.find("POIname") != -1) {
            configuration.POIname = value;
        }
        else if (name.find("PreProcess") != -1) {
            configuration.PreProcess = value;
        }
        else if (name.find("ScanLow") != -1) {
            configuration.ScanLow = stod(value);
        }
        else if (name.find("ScanHigh") != -1) {
            configuration.ScanHigh = stod(value);
        }
        else if (name.find("NumPoints") != -1) {
            configuration.NumPoints = stoi(value);
        }

        else {
            LOG(logERROR) << "Unexpected key word " << configline;

        }
    }
    configurations.push_back(configuration); // Last job to push
    LOG(logINFO) << "Found number of jobs " << configurations.size();
    return configurations;
}


int pull_and_correlation(const Config& config) {
    if (config.JobType.find("Pull") == -1) {
        return 0;
    }

    LOG(logINFO) << "Run job Pull and Correlation";

    string PathToWS = config.PathToWS;
    string RootFileName = config.RootFileName;
    string WSName = config.WSName;
    string MCName = config.MCName;
    string DataSetName = config.DataSetName;
    string OutDir = config.OutDir;
    string ObsData = config.ObsData;
    string PlotMassPoint = config.PlotMassPoint;

    string InputName = PathToWS+"/"+RootFileName;
    LimitCrossCheck::PlotFitCrossChecks( InputName.c_str(), 
            OutDir.c_str(),
            WSName.c_str(),
            MCName.c_str(),
            DataSetName.c_str(),
            ObsData.c_str(),
            PlotMassPoint.c_str(),
            PlotMassPoint.c_str() );

    for (int i: {1, 2}) {
        DrawClear(PlotMassPoint.c_str(), i, OutDir.c_str());
    }
    return 0;
}

int NPranking(const Config& config) {
    if (config.JobType.find("NPranking") == -1) {
        return 0;
    }

    LOG(logINFO) << "Run job NPranking";

    string PathToWS = config.PathToWS;
    string OutDir = config.OutDir;
    string RootFileName = config.RootFileName;
    string ChannelName = config.ChannelName;
    string MassPoint = config.MassPoint;
    string DataSetName = config.DataSetName;
    string WSName = config.WSName;
    string POIName = config.POIName;
    string MCName = config.MCName;
    string DataSetType = config.DataSetType;
    string LegendMP = config.LegendMP;
    string LegendName = config.LegendName;
    double ScanLow = -1;
    double ScanHigh = 1;
    double NumPoints = 5;


    string InputName = PathToWS+"/"+RootFileName;
    string OutputName = ChannelName + "_"+ DataSetType;
    runPulls(InputName.c_str(), OutDir.c_str(), POIName.c_str(), WSName.c_str(), MCName.c_str(), DataSetName.c_str(), OutputName.c_str(), "", false);

    runBreakdown(InputName.c_str(), OutDir.c_str(), WSName.c_str(), MCName.c_str(), DataSetName.c_str(), POIName.c_str(), ("config/"+OutputName+"_muhat_breakdown.xml").c_str(),"add","total",0.005,0.0,OutputName.c_str(),"DEBUG");

    drawPlot_pulls(LegendMP.c_str(), OutDir.c_str(), OutputName.c_str(), true, DataSetType.c_str(), LegendName.c_str(), "");
    return 0;
}


int LHscan(const Config& config) {
    if (config.JobType.find("LHscan") == -1) {
        return 0;
    }

    LOG(logINFO) << "Run job LHscan";

    string ProjectName = config.ProjectName;
    string OutDir = config.OutDir;
    string RootFileName = config.RootFileName;
    string WSName = config.WSName;
    string MCName = config.MCName;
    string DataName = config.DataName;
    double ScanLow = config.ScanLow;
    double ScanHigh = config.ScanHigh;
    double NumPoints = config.NumPoints;
    string POIname = config.POIname;
    string PreProcess = config.PreProcess;

    mkLHCur(ProjectName.c_str(), OutDir.c_str(), RootFileName.c_str(), WSName.c_str(), MCName.c_str(), DataName.c_str(), ScanLow, ScanHigh, NumPoints, POIname.c_str(), PreProcess.c_str());

    return 0;
}

void usage() {
    LOG(logINFO) << "Takes one argument: name of config.txt file";
}

int main(int argc, const char* argv[]) {

    if (argc < 2) {
        usage();
        return 1;
    }

    vector<Config> configurations;
    for (int i=1; i<argc; i++) {
        vector<Config> tmp = readConfigFile(argv[i]);
        configurations.insert(configurations.end(), tmp.begin(), tmp.end() );
    }
    for(Config configuration : configurations) {
        LOG(logINFO) << "Config job " << configuration.JobType;
        NPranking(configuration);
        pull_and_correlation(configuration);
        LHscan(configuration);
    }
    return 0;
}
