#include "RooFitExt.h"

namespace RooFitExt{
    void unfoldProdPdfComponents(const RooProdPdf& prod_pdf, RooArgSet& components, int recursion_count,
                                const int& recursion_limit){
        
        if (recursion_count >= recursion_limit)
            throw std::runtime_error( "failed to unfold product pdf components: recusion limit reached" );

        const RooArgList & pdf_list = prod_pdf.pdfList();
        if (pdf_list.getSize() == 1)
            components.add(pdf_list);
        else{
            for (auto pdf : pdf_list){
                if (strcmp(pdf->ClassName(), "RooProdPdf") == 0)
                    unfoldProdPdfComponents(*((RooProdPdf*)pdf), components, recursion_count, recursion_limit);
                else
                    components.add(*pdf);
            }
        }
    }
    RooRealVar* isolateConstraintEx(const RooAbsPdf& pdf, const RooArgSet& constraints){
        RooArgSet* components =  pdf.getComponents();
        components->remove(pdf);
        if (components->getSize()){
            for (auto c1: *components){
                for (auto c2: *components){
                    if (c1 == c2)
                        continue;
                    if (c2->dependsOn(*c1))
                        components->remove(*c1);
                }
            }
            if (components->getSize() > 1)
                throw std::runtime_error("failed to isolate proper nuisance parameter");
            else if (components->getSize() == 1)
                return (RooRealVar*) components->first();
        }
        else
            return isolateConstraint(pdf, constraints);
        return NULL;
    }

    RooRealVar* isolateConstraint(const RooAbsPdf& pdf, const RooArgSet& constraints){
        for (auto np : constraints)
            if (pdf.dependsOn(*np))
                return (RooRealVar*) np;
        return NULL;        
    }
    ConstraintSet pairConstraints(const RooArgSet& constraintPdfs, const RooArgSet& nuisanceParams,
                                  const RooArgSet& globalObs){
        ConstraintSet ret;
        for (const auto pdf : constraintPdfs){
            RooArgSet* dependentNuis = pdf->getDependents(nuisanceParams);
            if ((dependentNuis->size() > 1) || (dependentNuis->size() == 0))
                throw std::runtime_error("failed to isolate proper nuisance parameter");
            RooArgSet* dependentGlobs = pdf->getDependents(globalObs);
            if ((dependentGlobs->size() > 1) || (dependentGlobs->size() == 0))
                throw std::runtime_error("failed to isolate proper global observables");
            ret.pdfs.add(*pdf);
            ret.nuis.add(*dependentNuis->first());
            ret.globs.add(*dependentGlobs->first());
        }
        return ret;
    }
    
    void unfoldConstraints(const RooArgSet& constraintPdfs, RooArgSet& observables,
                           RooArgSet& nuisanceParams, RooArgSet* unfoldedConstraintPdfs,
                           const std::vector<std::string>constrPdfClsList,
                           int recursion_count, const int& recursion_limit,
                           const bool& stripDisconnected){
        
        if (recursion_count >= recursion_limit)
            throw std::runtime_error( "failed to unfold constraints: recusion limit reached" );
        
        for (const auto pdf : constraintPdfs){
            std::string class_name = pdf->ClassName();
            if (std::find(std::begin(constrPdfClsList), std::end(constrPdfClsList), class_name) == std::end(constrPdfClsList)){
                RooArgSet* allConstraints = ((RooAbsPdf *)pdf)->getAllConstraints(observables, nuisanceParams, stripDisconnected);
                unfoldConstraints(*allConstraints, observables, nuisanceParams, unfoldedConstraintPdfs,
                                  constrPdfClsList, recursion_count + 1, recursion_limit, stripDisconnected);
            }
            else
                unfoldedConstraintPdfs->add(*pdf);
        }
    }
    
    std::string getReconstructedFormulaStr(const RooFormula &formula) {
        std::string formula_str = formula.formulaString();
        const RooArgSet dependents = formula.actualDependents();
        for (unsigned int i = 0; i < dependents.size(); ++i) {
            const auto& var = dependents[i];
            std::stringstream regexStr;
            regexStr << "x\\[" << i << "\\]|@" << i;
            std::regex regex(regexStr.str());
            std::string replacement = var->GetName();
            formula_str = std::regex_replace(formula_str, regex, replacement);
        }
      return formula_str;
    }
    std::string formatFunctionStr(const std::string class_name, const std::string name, 
                                  const std::string formula_str){
        std::string ret = class_name + "::" + name + "[ " + formula_str + " ]";
        return ret;
    }
    std::string getFunctionStrRepr(RooFormulaVar &formula_var){
        const std::string formula_str = getReconstructedFormulaStr(formula_var.formula());
        std::string ret = formatFunctionStr(formula_var.ClassName(), formula_var.GetName(), formula_str );
        return ret;
    }
    std::string getFunctionStrRepr(RooProduct &product_func){
        const RooArgList components = product_func.components();
        std::string formula_str = "";
        unsigned int n_component = components.size();
        for (unsigned int i = 0; i < n_component; ++i) {
            const auto& var = components[i];
            formula_str += var.GetName();
            if (i != n_component - 1)
                formula_str += " * ";
        }
        std::string ret = formatFunctionStr(product_func.ClassName(), product_func.GetName(), formula_str);
        return ret;
    }
    std::string getPrintStr(RooPrintable &printableObj, Int_t  contents, Int_t  style,
                            const TString &indent, const bool& strip_newline){
        std::stringstream s;
        if (contents < 0){
            Option_t *options= 0;
            contents = printableObj.defaultPrintContents(options);
        }
        if (style < 0){
            Option_t *options= 0;
            style = printableObj.defaultPrintStyle(options);
        }
        printableObj.printStream(s, contents, RooPrintable::StyleOption(style), indent);
        std::string ret = s.str();
        if (strip_newline)
            ret.erase(std::remove(ret.begin(), ret.end(), '\n'), ret.end());
        return ret;
    }
    
    
    RooArgSetStrData getStrData(RooArgSet & components, const bool& fill_classes,
                                const bool& fill_definitions, Int_t contents,
                                Int_t style, const TString &indent){
        unsigned int n_component = components.size();
        RooArgSetStrData ret(n_component);
        for (unsigned i=0; i < n_component; ++i){
            const auto& component = components[i];
            ret.names[i] = component->GetName();
            if (fill_classes)
                ret.classes[i] = component->ClassName();
            if (fill_definitions)
                ret.definitions[i] = getPrintStr(*component, contents, style, indent, true);
        }
        return ret;
    }
};

