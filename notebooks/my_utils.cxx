
// _____________________________________________________________________________
// Split strings according to separator
vector<string> parseString(string str, string sep) {
  vector<string> parsed;
  int pos = 0;
  bool first = true;
  if (str.size() == 0) return parsed;
  if (str.find(sep) == string::npos) {
    parsed.push_back(str);
    return parsed;
  }

  while (true) {
    int newPos = str.find(sep, pos);
    if (str.find(sep, pos) == string::npos) {
      if (!first) parsed.push_back(str.substr(pos, newPos-pos));
      break;
    }

    string sub = str.substr(pos, newPos-pos);
    parsed.push_back(sub);
    pos = newPos+1;
    first = false;
  }

  return parsed;
}

// _____________________________________________________________________________
// Compare two floating point numbers, see
// http://randomascii.wordpress.com/2012/02/25/comparing-floating-point-numbers-2012-edition/
// for original code
bool AlmostEqualUlpsAndAbs(float A, float B, float maxDiff, int maxUlpsDiff) {
  // Check if the numbers are really close -- needed  when comparing numbers
  // near zero.
  float absDiff = fabs(A - B);
  if (absDiff <= maxDiff) return true;

  MyFloat_t uA(A);
  MyFloat_t uB(B);

  // Different signs means they do not match.
  if (uA.Negative() != uB.Negative()) return false;

  // Find the difference in ULPs.
  int ulpsDiff = abs(uA.i - uB.i);
  if (ulpsDiff <= maxUlpsDiff) return true;

  return false;
}

// _____________________________________________________________________________
// Split a RooProdPdf into its components
void FindUniqueProdComponents( RooProdPdf* Pdf, RooArgSet& Components ) {
  static int counter = 0;
  counter++;

  if (counter > 50) {
    LOG(logERROR) << "FindUniqueProdComponents detected infinite loop. Please check.";
    exit(1);
  }

  RooArgList pdfList = Pdf->pdfList();
  if (pdfList.getSize() == 1) {
    LOG(logINFO) << "FindUniqueProdComponents " << pdfList.at(0)->GetName() << " is fundamental.";
    Components.add(pdfList);
  } else {
    TIterator* pdfItr = pdfList.createIterator();
    RooAbsArg* nextArg;
    while ((nextArg = (RooAbsArg*)pdfItr->Next())) {
      RooProdPdf* Pdf = (RooProdPdf*)nextArg;
      if (string(Pdf->ClassName()) != "RooProdPdf") {
        LOG(logINFO) << "FindUniqueProdComponents " << Pdf->GetName() << " is no RooProdPdf. Adding it.";
        Components.add(*Pdf);
        continue;
      }
      FindUniqueProdComponents(Pdf, Components);
    }
    delete pdfItr;
  }
  counter = 0;
}


int get_linked_list(RooLinkedList& l, const RooCmdArg& arg1 = RooCmdArg::none(), const RooCmdArg& arg2 = RooCmdArg::none(), const RooCmdArg& arg3 = RooCmdArg::none(), const RooCmdArg& arg4 = RooCmdArg::none(), const RooCmdArg& arg5 = RooCmdArg::none(), const RooCmdArg& arg6 = RooCmdArg::none(), const RooCmdArg& arg7 = RooCmdArg::none(), const RooCmdArg& arg8 = RooCmdArg::none(), const RooCmdArg& arg9 = RooCmdArg::none(), const RooCmdArg& arg10 = RooCmdArg::none(), const RooCmdArg& arg11 = RooCmdArg::none(), const RooCmdArg& arg12 = RooCmdArg::none(), const RooCmdArg& arg13 = RooCmdArg::none(), const RooCmdArg& arg14 = RooCmdArg::none(), const RooCmdArg& arg15 = RooCmdArg::none(), const RooCmdArg& arg16 = RooCmdArg::none())
{
  l.Add((TObject*)&arg1);   l.Add((TObject*)&arg2);
  l.Add((TObject*)&arg3);   l.Add((TObject*)&arg4);
  l.Add((TObject*)&arg5);   l.Add((TObject*)&arg6);
  l.Add((TObject*)&arg7);   l.Add((TObject*)&arg8);
  l.Add((TObject*)&arg9);   l.Add((TObject*)&arg10);
  l.Add((TObject*)&arg11);  l.Add((TObject*)&arg12);
  l.Add((TObject*)&arg13);  l.Add((TObject*)&arg14);
  l.Add((TObject*)&arg15);  l.Add((TObject*)&arg16);
  return 0;
}


// _____________________________________________________________________________
TGraph* makeGraph(string title, int n, double* x_ary, double* y_ary) {
  TGraph* graph = new TGraph(n, x_ary, y_ary);
  graph->SetTitle("");
  graph->GetXaxis()->SetTitle("X");
  graph->GetYaxis()->SetTitle(title.c_str());
  return graph;
}

// _____________________________________________________________________________
TGraphAsymmErrors* makeGraphErr(string title, int n, double* x_ary, double* central, double* errlo, double* errhi) {
  TGraphAsymmErrors* graph = new TGraphAsymmErrors(n, x_ary, central, NULL, NULL, errlo, errhi);
  graph->SetTitle("");
  graph->GetXaxis()->SetTitle("X");
  graph->GetYaxis()->SetTitle(title.c_str());
  return graph;
}

// _____________________________________________________________________________
TGraphAsymmErrors* makeGraphErr(string title, int n, double* x_ary, double* central, double* cenlo, double* cenhi, double* errlo, double* errhi) {
  TGraphAsymmErrors* graph = new TGraphAsymmErrors(n, x_ary, central, cenlo, cenhi, errlo, errhi);
  graph->SetTitle("");
  graph->GetXaxis()->SetTitle("X");
  graph->GetYaxis()->SetTitle(title.c_str());
  return graph;
}

// Save canvas
void save(string baseName, vector<string> type, TCanvas* c1) {
  system("mkdir -vp figures");

  for (auto t : type) {
    stringstream saveName;
    saveName << "figures/" << baseName << "." << t;
    LOG(logINFO) << "Save output as " << saveName.str();
    c1->SaveAs(saveName.str().c_str());
  }
}

