#ifndef __QSROOTMACROS_ROOFITUTILS__
#define __QSROOTMACROS_ROOFITUTILS__

#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <stdexcept>
#include <memory>
#include "RooAbsBinning.h"
#include "RooAbsPdf.h"
#include "RooRealVar.h"
#include "RooArgSet.h"
#include "RooAbsReal.h"

namespace {
    inline bool starts_with(std::string_view str, std::string_view prefix) {
#if __cplusplus >= 202002L
        return str.starts_with(prefix);
#else
        return str.size() >= prefix.size() && 
               str.compare(0, prefix.size(), prefix) == 0;
#endif
    }
}

namespace RooFitUtils{

    /**
    * @struct RangeGuard
    * @brief Saves, sets, and restores a named range on a RooRealVar.
    *
    * Ensures that any range installed by PdfBinner is removed (or restored
    * to its previous bounds) on exit, leaving the variable in exactly the
    * state it was found in.
    */
    struct RangeGuard {
        RooRealVar& var;
        std::string name;
        bool        hadRange;
        double      oldMin = 0.0, oldMax = 0.0;

        RangeGuard(RooRealVar& v, double lo, double hi, const std::string& n)
            : var(v), name(n)
        {
            hadRange = var.hasRange(name.c_str());
            if (hadRange) {
                oldMin = var.getMin(name.c_str());
                oldMax = var.getMax(name.c_str());
            }
            var.setRange(name.c_str(), lo, hi);
        }

        ~RangeGuard() {
            if (hadRange) var.setRange(name.c_str(), oldMin, oldMax);
            else {
                var.removeMin(name.c_str());
                var.removeMax(name.c_str());
            }
        }

        RangeGuard(const RangeGuard&)            = delete;
        RangeGuard& operator=(const RangeGuard&) = delete;
        RangeGuard(RangeGuard&&)                 = default;
        RangeGuard& operator=(RangeGuard&&)      = delete;
    };

    /**
    * @struct DefaultRangeGuard
    * @brief Saves, sets, and restores the default (unnamed) range on a RooRealVar.
    *
    * Calls ``observable.setRange(lo, hi)`` (no name argument) to override the
    * default domain, and restores the original bounds on destruction.
    */
    struct DefaultRangeGuard {
        RooRealVar& var;
        double      oldMin, oldMax;

        DefaultRangeGuard(RooRealVar& v, double lo, double hi)
            : var(v), oldMin(v.getMin()), oldMax(v.getMax())
        {
            var.setRange(lo, hi);
        }

        ~DefaultRangeGuard() {
            var.setRange(oldMin, oldMax);
        }

        DefaultRangeGuard(const DefaultRangeGuard&)            = delete;
        DefaultRangeGuard& operator=(const DefaultRangeGuard&) = delete;
        DefaultRangeGuard(DefaultRangeGuard&&)                 = default;
        DefaultRangeGuard& operator=(DefaultRangeGuard&&)      = delete;
    };

    /**
    * @struct RangeGuards
    * @brief Installs and RAII-restores multiple named ranges on a single RooRealVar.
    *
    * Each (lo, hi, name) triple is managed by an individual RangeGuard.
    * Optionally also overrides the default (unnamed) range via DefaultRangeGuard.
    *
    * @param v           The variable to modify.
    * @param lows        Lower bounds, one per range.
    * @param highs       Upper bounds, one per range.
    * @param names       Range names, one per range.
    * @param defaultLo   If finite, also sets the default range to
    *                    [defaultLo, defaultHi].
    * @param defaultHi   Upper bound for the default range override.
    */
    struct RangeGuards {
        std::vector<RangeGuard>              guards;
        std::unique_ptr<DefaultRangeGuard>   defaultGuard;

        RangeGuards(RooRealVar&                      v,
                    const std::vector<double>&        lows,
                    const std::vector<double>&        highs,
                    const std::vector<std::string>&   names,
                    double defaultLo = std::numeric_limits<double>::quiet_NaN(),
                    double defaultHi = std::numeric_limits<double>::quiet_NaN())
        {
            if (lows.size() != highs.size() || lows.size() != names.size())
                throw std::invalid_argument(
                    "RangeGuards: lows, highs, and names must have the same length.");

            guards.reserve(lows.size());
            for (size_t i = 0; i < lows.size(); ++i)
                guards.emplace_back(v, lows[i], highs[i], names[i]);

            if (!std::isnan(defaultLo) && !std::isnan(defaultHi))
                defaultGuard = std::make_unique<DefaultRangeGuard>(v, defaultLo, defaultHi);
        }

        RangeGuards(const RangeGuards&)            = delete;
        RangeGuards& operator=(const RangeGuards&) = delete;
        RangeGuards(RangeGuards&&)                 = default;
        RangeGuards& operator=(RangeGuards&&)      = delete;
    };

    /**
    * @struct MsgSilenceGuard
    * @brief Temporarily suppresses a configurable set of RooFit message topics
    *        on all active streams, restoring the original topic masks on destruction.
    *
    * Usage:
    * @code
    *   MsgSilenceGuard silence({RooFit::MsgTopic::Eval,
    *                            RooFit::MsgTopic::Minimization});
    * @endcode
    */
    struct MsgSilenceGuard {
        std::vector<int>              savedTopics; ///< Original topic bitmask per stream.
        std::vector<RooFit::MsgTopic> topics;      ///< Topics to suppress.

        explicit MsgSilenceGuard(std::initializer_list<RooFit::MsgTopic> topics_)
            : topics(topics_)
        {
            RooMsgService& svc = RooMsgService::instance();
            const int      n   = svc.numStreams();
            savedTopics.resize(n);
            for (int i = 0; i < n; ++i) {
                RooMsgService::StreamConfig& s = svc.getStream(i);
                savedTopics[i] = s.topic;
                for (RooFit::MsgTopic t : topics) s.removeTopic(t);
            }
        }

        ~MsgSilenceGuard() {
            RooMsgService& svc = RooMsgService::instance();
            const int      n   = std::min(svc.numStreams(),
                                        static_cast<int>(savedTopics.size()));
            for (int i = 0; i < n; ++i)
                svc.getStream(i).topic = savedTopics[i];
        }

        MsgSilenceGuard(const MsgSilenceGuard&)            = delete;
        MsgSilenceGuard& operator=(const MsgSilenceGuard&) = delete;
    };

    /**
     * @struct DatasetStruct
     * @brief Flat storage for entries extracted from a RooAbsData dataset.
     *
     * Observable values are stored in column-major order:
     * @code
     *   value of observable j for entry i = observable_values[i + j * n_entries]
     * @endcode
     *
     * @param n_entries Number of dataset entries.
     * @param n_obs     Number of observables per entry.
     */
    struct DatasetStruct {
      std::vector<double> observable_values;
      std::vector<double> weights;
      std::vector<std::string> category_labels;
      std::vector<int> category_index;
      DatasetStruct(const size_t &n_entries, const size_t &n_obs){
          observable_values = std::vector<double>(n_obs * n_entries);
          weights = std::vector<double>(n_entries);
          category_labels = std::vector<std::string>(n_entries);
          category_index = std::vector<int>(n_entries);
      }
    } ;

    /**
     * @brief Test whether a parameter value is close to its lower bound.
     *
     * Returns @c true when the parameter's current value lies within the fraction
     * @p threshold of the total range from the minimum:
     * @code
     *   val < (1 - threshold) * min + threshold * max
     * @endcode
     * Returns @c false if the parameter has no finite bounds.
     *
     * @param param      Parameter to test.
     * @param threshold  Fractional proximity threshold (default 0.1 → inner 10%).
     */
    bool ParameterCloseToMin(RooRealVar* param, float threshold=0.1){
        if ((!param->hasMin()) || (!param->hasMax()))
            return false;
        return param->getVal() < ((1. - threshold) * param->getMin() + threshold * param->getMax());
    }

    /**
     * @brief Test whether a parameter value is close to its upper bound.
     *
     * Symmetric counterpart to ParameterCloseToMin().
     *
     * @param param      Parameter to test.
     * @param threshold  Fractional proximity threshold (default 0.1 → inner 10%).
     */
    bool ParameterCloseToMax(RooRealVar* param, float threshold=0.1){
        if ((!param->hasMin()) || (!param->hasMax()))
            return false;
        return param->getVal() > ((1. - threshold) * param->getMax() + threshold * param->getMin());
    }

    /**
     * @brief Test whether a parameter value is close to either bound.
     *
     * Equivalent to @c ParameterCloseToMin(param,threshold) ||
     *                  @c ParameterCloseToMax(param,threshold).
     *
     * @param param      Parameter to test.
     * @param threshold  Fractional proximity threshold (default 0.1).
     */
    bool ParameterCloseToBoundary(RooRealVar* param, float threshold=0.1){
        return ParameterCloseToMin(param, threshold) || ParameterCloseToMax(param, threshold);
    }

    /**
     * @brief Test whether a parameter's value is within @p nsigma of a bound.
     *
     * Uses the asymmetric errors from @c getErrorLo() / @c getErrorHi():
     * @code
     *   at_low  = (val - min) < nsigma * |errorLo|
     *   at_high = (max - val) < nsigma *  errorHi
     * @endcode
     *
     * @param param   Parameter to test.
     * @param nsigma  Number of sigma from the boundary (default 1.0).
     */
    bool ParameterAtBoundary(const RooRealVar* param, float nsigma=1.0){
        const double value = param->getVal();
        return ((value - param->getMin()) < nsigma * -1. * param->getErrorLo()) ||
               ((param->getMax() - value) < nsigma * param->getErrorHi());
    }

    /**
     * @brief Filter a RooArgSet to parameters matching a constancy flag.
     *
     * @param args        Input set of RooRealVar parameters.
     * @param isConstant  If @c true (default), return only constant parameters;
     *                    if @c false, return only floating parameters.
     * @return            Subset of @p args satisfying the constancy condition.
     */
    RooArgSet GetConstantParameters(RooArgSet* args, bool isConstant=true){
        RooArgSet result;
        for (auto const *arg: *args)
            if ((static_cast<const RooRealVar*>(arg))->isConstant() == isConstant)
                result.add(*arg);
        return result;
    }

    /**
     * @brief Return the subset of parameters close to their lower bound.
     * @param args       Input parameter set.
     * @param threshold  Proximity threshold forwarded to ParameterCloseToMin().
     */
    RooArgSet GetParametersCloseToMin(RooArgSet* args, float threshold = 0.1) {
        RooArgSet result;
        for (auto* arg : *args)
            if (ParameterCloseToMin(static_cast<RooRealVar*>(arg), threshold))
                result.add(*arg);
        return result;
    }

    /**
     * @brief Return the subset of parameters close to their upper bound.
     * @param args       Input parameter set.
     * @param threshold  Proximity threshold forwarded to ParameterCloseToMax().
     */
    RooArgSet GetParametersCloseToMax(RooArgSet* args, float threshold = 0.1) {
        RooArgSet result;
        for (auto* arg : *args)
            if (ParameterCloseToMax(static_cast<RooRealVar*>(arg), threshold))
                result.add(*arg);
        return result;
    }

    /**
     * @brief Return the subset of parameters close to either bound.
     * @param args       Input parameter set.
     * @param threshold  Proximity threshold forwarded to ParameterCloseToBoundary().
     */
    RooArgSet GetParametersCloseToBoundary(RooArgSet* args, float threshold=0.1){
        RooArgSet result;
        for (auto* arg : *args)
            if (ParameterCloseToBoundary(static_cast<RooRealVar*>(arg), threshold))
                result.add(*arg);
        return result;
    }

    /**
     * @brief Return the subset of parameters whose values are within @p nsigma
     *        of a bound, as determined by ParameterAtBoundary().
     *
     * @param args  Input parameter set.
     * @param nsigma  Number of sigma from the boundary (default 1.0).
     */
    RooArgSet GetBoundaryParameters(const RooArgSet* args, float nsigma=1.0){
        RooArgSet result;
        for (auto const *arg: *args)
            if (ParameterAtBoundary(static_cast<const RooRealVar*>(arg), nsigma))
                result.add(*arg);
        return result;
    }

    /**
     * @brief Expand parameter ranges for those close to a boundary.
     *
     * For each parameter in @p args that is close to its minimum (or maximum),
     * the range is extended symmetrically by the same amount on the opposite side.
     * Each output set must be empty or owning. It owns the snapshots added
     * before or after expansion and deletes them when the set is destroyed.
     *
     * @param args              The set is borrowed. Its parameters change in place.
     * @param threshold         Proximity threshold for ParameterCloseToMin/Max().
     * @param expand_min        If @c true, expand ranges for parameters near minimum.
     * @param expand_max        If @c true, expand ranges for parameters near maximum.
     * @param outOrigArgsAtMin  If non-null, receives clones of parameters near min
     *                          before expansion.
     * @param outNewArgsAtMin   If non-null, receives clones of parameters near min
     *                          after expansion.
     * @param outOrigArgsAtMax  If non-null, receives clones of parameters near max
     *                          before expansion.
     * @param outNewArgsAtMax   If non-null, receives clones of parameters near max
     *                          after expansion.
     */
    void ExpandParametersRange(const RooArgSet* args, float threshold = 0.1,
                               bool expand_min = true, bool expand_max = true,
                               RooArgSet* outOrigArgsAtMin = nullptr,
                               RooArgSet* outNewArgsAtMin  = nullptr,
                               RooArgSet* outOrigArgsAtMax = nullptr,
                               RooArgSet* outNewArgsAtMax  = nullptr)
    {
        for (auto *arg: *args){
            RooRealVar* param = dynamic_cast<RooRealVar*>(arg);
            if (!param)
                continue;
            if (expand_min && ParameterCloseToMin(param, threshold)){
                const double val = param->getVal();
                if (outOrigArgsAtMin != nullptr) {
                    outOrigArgsAtMin->addClone(*param);
                }
                param->setMin(val - (param->getMax() - val));
                if (outNewArgsAtMin != nullptr) {
                    outNewArgsAtMin->addClone(*param);
                }
            }
            else if (expand_max && ParameterCloseToMax(param, threshold)){
                const double val = param->getVal();
                if (outOrigArgsAtMax != nullptr) {
                    outOrigArgsAtMax->addClone(*param);
                }
                param->setMax(val + (val - param->getMin()));
                if (outNewArgsAtMax != nullptr) {
                    outNewArgsAtMax->addClone(*param);
                }
            }
        }
    }

    // =========================================================================
    // RooFitUtils::RooArgSet
    // =========================================================================

    namespace ArgSet {

    /**
     * @brief Append a suffix to the name of every object in a RooArgSet.
     *
     * The set's membership is unchanged. Each borrowed member is renamed
     * in place to @c "<original>_<suffix>", including in other sets that
     * refer to the same object.
     *
     * @param args    Set of objects to rename.
     * @param suffix  Suffix string (without leading underscore).
     */
    void RenameWithSuffix(const RooArgSet* args, const char* suffix){
        for (auto *arg: *args){
            std::string newName = std::string(arg->GetName()) + "_" + suffix;
            arg->SetName(newName.c_str());
        }
    }

    /**
     * @brief Select objects from a RooArgSet by ROOT class name.
     *
     * Uses @c InheritsFrom() so derived classes are included.
     *
     * @param args       Input set.
     * @param classname  ROOT class name string (e.g. @c "RooRealVar").
     * @return           Subset whose objects inherit from @p classname.
     */
    RooArgSet SelectByClass(const RooArgSet* args, const char* classname){
        RooArgSet result;
        for (auto const* arg : *args)
            if (arg->IsA()->InheritsFrom(classname))
                result.add(*arg);
        return result;
    }

    /**
     * @brief Exclude objects from a RooArgSet by ROOT class name.
     *
     * Complement of SelectByClass().
     *
     * @param args       Input set.
     * @param classname  ROOT class name string.
     * @return           Subset whose objects do @b not inherit from @p classname.
     */
    RooArgSet ExcludeByClass(const RooArgSet* args, const char* classname){
        RooArgSet result;
        for (auto const* arg : *args)
            if (!arg->IsA()->InheritsFrom(classname))
                result.add(*arg);
        return result;
    }

    /**
     * @brief Select objects whose names start with any of the given prefixes.
     *
     * @param args      Input set.
     * @param prefixes  List of prefix strings; an object is included if its name
     *                  starts with at least one prefix.
     * @return          Matching subset, preserving input iteration order.
     */
    RooArgSet SelectByPrefixes(const RooArgSet* args, const std::vector<std::string>& prefixes) {
        RooArgSet result;
        
        for (const auto* arg : *args) {
            std::string_view name = arg->GetName();
            for (const auto& prefix : prefixes) {
                if (starts_with(name, prefix)) {
                    result.add(*arg);
                    break;
                }
            }
        }
        
        return result;
    }

    /**
     * @brief Select parameters that @p source depends on.
     *
     * @param args    Candidate parameter set.
     * @param source  RooAbsArg whose dependency graph is queried.
     * @return        Subset of @p args that @p source depends on.
     */
    RooArgSet SelectDependentParameters(const RooArgSet* args, const RooAbsArg* source){
        RooArgSet result;
        for (auto const *arg: *args)
            if (source->dependsOn(*arg))
                result.add(*arg);
        return result;
    }

    /**
     * @brief Return the set difference @p args1 \\ @p args2.
     *
     * @param args1  Minuend set.
     * @param args2  Set of objects to exclude.
     * @return       Objects in @p args1 that are not present in @p args2.
     */
    RooArgSet GetSetDifference(const RooArgSet* args1, const RooArgSet* args2){
        RooArgSet result;
        for (auto const *arg: *args1)
            if (!args2->find(*arg))
                result.add(*arg);
        return result;
    }

    /**
     * @brief Set the index of each RooCategory in a list from a parallel index vector.
     *
     * @tparam T         Integer type of the index values.
     * @param cats       Borrowed list whose categories change index in place.
     * @param indices    New index values, one per category.
     * @return           Index of the last category whose value actually changed,
     *                   or @c -1 if none changed.
     *
     * @throws std::runtime_error if @p cats and @p indices differ in size, or if
     *         any element of @p cats is not a RooCategory.
     */
    template<typename T>
    int SetCategoryIndices(const RooArgList* cats, const std::vector<T>* indices){
        int changedIndex = -1;
        if (cats->size() != indices->size())
            throw std::runtime_error("category index size mismatch");
        for (size_t i = 0; i < indices->size(); ++i){
            RooCategory* cat = dynamic_cast<RooCategory*>(cats->at(i));
            if (!cat)
                throw std::runtime_error("encountered non-RooCategory instance");
            if (cat->getIndex() != indices->at(i)){
                changedIndex = i;
                cat->setIndex(indices->at(i));
            }
        }
        return changedIndex;
    }

    /**
     * @brief Serialise a RooArgSet to a plain-text file.
     *
     * Each line contains either:
     * - For RooRealVar: @c "name value isConstant min max"
     * - For RooCategory: @c "name currentIndex isConstant"
     *
     * Non-RooRealVar, non-RooCategory objects are silently skipped.
     *
     * @param args       Set to serialise.
     * @param filename   Output file path. Existing content is overwritten.
     * @param precision  Decimal precision for floating-point values (default 8).
     */
    void SaveDataAsTxt(const RooArgSet* args, const std::string& filename,
                       size_t precision = 8)
    {
        std::ofstream outfile(filename, std::ofstream::trunc);
        for (auto arg: *args){
            RooRealVar* v = dynamic_cast<RooRealVar*>(arg);
            if (v)
                outfile << v->GetName() <<" "<<std::fixed<<std::setprecision(precision)<<v->getVal()<<" "<<v->isConstant()<<" "<<
                std::fixed<<std::setprecision(precision)<<v->getMin()<<" "<<
                std::fixed<<std::setprecision(precision)<<v->getMax()<<std::endl;
            else{
                RooCategory* cat = dynamic_cast<RooCategory*>(arg);
                if (cat)
                    outfile<<cat->GetName()<<" "<<cat->getCurrentIndex()<<" "<<cat->isConstant()<<std::endl;
            }
        }
        outfile.close();
    }

    } // namespace ArgSet

    // =========================================================================
    // RooFitUtils::RooAbsData
    // =========================================================================

    namespace AbsData {

        /**
         * @struct RooArgSetInfo
         * @brief Snapshots the class names and object names of a RooArgSet.
         *
         * Useful for inspecting or serialising the contents of a RooArgSet without
         * retaining a reference to the original objects.
         *
         * @param argset  RooArgSet to snapshot.
         */
        struct RooArgSetInfo {
            std::vector<std::string> class_names;
            std::vector<std::string> names;
            RooArgSetInfo(const RooArgSet* argset) {
                const size_t n_obj = argset->size();
                class_names.resize(n_obj);
                names.resize(n_obj);
                for (size_t i = 0; i < n_obj; i++) {
                    class_names[i] = (*argset)[i]->ClassName();
                    names[i]       = (*argset)[i]->GetName();
                }
            }
        };

    /**
     * @brief Extract the RooCategory from a dataset's RooArgSet, if present.
     *
     * Iterates over the dataset's variables and returns the first RooCategory
     * found. Returns @c nullptr if no category is present.
     *
     * @param dataset  Dataset to inspect.
     * @return         Pointer to the RooCategory, or @c nullptr.
     */
    RooCategory* GetDatasetCategory(const RooAbsData* dataset){
        RooCategory* category = 0;
        const RooArgSet* argset = dataset->get();
        for (auto &arg: *argset){
            if (strcmp((static_cast<RooAbsArg*>(arg))->ClassName(), "RooCategory") == 0){
                category = (RooCategory*) arg;
                break;
            }
        }
        return category;
    }

    /**
     * @brief Extract all RooRealVar observables from a dataset's RooArgSet.
     *
     * @param dataset  Dataset to inspect.
     * @return         RooArgSet containing only the RooRealVar members.
     */
    RooArgSet GetDatasetObservables(const RooAbsData* dataset){
        RooArgSet observables;
        const RooArgSet* argset = dataset->get();
        for (auto &arg: *argset){
            if (strcmp((static_cast<RooAbsArg*>(arg))->ClassName(), "RooRealVar") == 0)
                observables.add(*arg);
        }
        return observables;
    }
    
    /**
     * @brief Extract data from a dataset into a flat DatasetStruct.
     *
     * Like ExtractCategoryData() but without category information.
     *
     * @param dataset      Source dataset.
     * @return             Populated DatasetStruct of length @c dataset->numEntries().
     */
    DatasetStruct ExtractData(const RooAbsData* dataset) {
        const size_t n_entries = dataset->numEntries();
        RooArgSet    obs       = GetDatasetObservables(dataset);
        const size_t n_obs     = obs.size();
    
        DatasetStruct result(n_entries, n_obs);
    
        for (size_t i = 0; i < n_entries; i++) {
            dataset->get(i);
            size_t j = 0;
            for (const RooAbsArg* arg : obs) {
                result.observable_values[i + j * n_entries] =
                    static_cast<const RooRealVar*>(arg)->getVal();
                ++j;
            }
            result.weights[i] = dataset->weight();
        }
        return result;
    }

    /**
     * @brief Extract data from a categorised dataset into a flat DatasetStruct.
     *
     * Reads observable values, event weights, and per-entry category label and
     * index. Observable values are stored column-major:
     * @code
     *   observable_values[i + j * n_entries]
     * @endcode
     *
     * @param dataset      Source dataset.
     * @return             Populated DatasetStruct of length @c dataset->numEntries().
     */
    DatasetStruct ExtractCategoryData(const RooAbsData* dataset) {
        const size_t n_entries = dataset->numEntries();
    
        RooArgSet          obs = GetDatasetObservables(dataset);
        const RooCategory* cat = GetDatasetCategory(dataset);
        const size_t       n_obs = obs.size();
    
        DatasetStruct result(n_entries, n_obs);
    
        for (size_t i = 0; i < n_entries; i++) {
            dataset->get(i);
            size_t j = 0;
            for (const RooAbsArg* arg : obs) {
                result.observable_values[i + j * n_entries] =
                    static_cast<const RooRealVar*>(arg)->getVal();
                ++j;
            }
            result.weights[i]         = dataset->weight();
            result.category_labels[i] = cat ? cat->getLabel() : "";
            result.category_index[i]  = cat ? cat->getIndex() : 0;
        }
        return result;
    }

    /**
     * @brief Copy weighted entries from one dataset into another.
     *
     * Reads each entry from @p source, sets the corresponding value on
     * @p target_var, and appends a weighted row to @p target.
     *
     * @param source      Source dataset to read from.
     * @param target      Target dataset to append to.
     * @param source_var  Observable in @p source to read values from.
     * @param target_var  Observable in @p target to write values to.
     * @param weight      Weight variable used when adding rows to @p target.
     */
     void CopyData(const RooAbsData* source, RooAbsData* target, const RooRealVar* source_var,
                   RooRealVar* target_var, RooRealVar* weight){
         for (size_t i = 0; i < source->numEntries(); i++){
             source->get(i);
             double weight_val = source->weight();
             weight->setVal(weight_val);
             target_var->setVal(source_var->getVal());
             target->add(RooArgSet(*target_var, *weight), weight_val);
         }
    }

    /**
     * @brief Fill a RooAbsData dataset from a plain value array.
     *
     * Each element of @p values is set on @p observable and appended as an
     * unweighted row.
     *
     * @param dataset     Dataset to fill.
     * @param observable  Observable variable to set before each @c add().
     * @param values      C-array of length @p size containing observable values.
     * @param size        Number of entries to add.
     */
    void FillDataSetValues(RooAbsData* dataset, RooRealVar* observable,
                           double *values, const size_t &size){
        RooArgSet row(*observable);
        for (size_t i = 0; i < size; i++){
            observable->setVal(values[i]);
            dataset->add(row);
        }
    }

    /**
     * @brief Fill a RooAbsData dataset from an interleaved value-weight array.
     *
     * @p values is interpreted as pairs @c {obs, weight}: element @c 2*i is the
     * observable value and @c 2*i+1 is the weight for entry @c i.
     *
     * If @p weightVar is provided it is set to the weight and included in the
     * RooArgSet passed to @c add(); otherwise the weight is passed only as the
     * numeric argument to @c add().
     *
     * @param dataset     Dataset to fill.
     * @param observable  Observable variable.
     * @param values      Interleaved array of length @c 2*size: {v0,w0,v1,w1,...}.
     * @param size        Number of entries to add.
     * @param weightVar   Optional weight RooRealVar. Pass @c nullptr to omit.
     */
    void FillWeightedDataSetValues(RooAbsData* dataset, RooRealVar* observable,
                                   double* values, const size_t& size,
                                   RooRealVar* weightVar = nullptr){
        RooArgSet row(*observable);
        if (weightVar){
            row.add(*weightVar);
            for (size_t i = 0; i < size; i++){
                observable->setVal(values[2 * i]);
                weightVar->setVal(values[2 * i + 1]);
                dataset->add(row, values[2 * i + 1]);
            }
        }
        else {
            for (size_t i = 0; i < size; i++){
                observable->setVal(values[2 * i]);
                dataset->add(row, values[2 * i + 1]);
            }
        }
    }

    } // namespace AbsData


    // =========================================================================
    // RooFitUtils::RooAbsPdf
    // =========================================================================

    namespace AbsPdf {

    /**
     * @brief Return the expected number of events for an extended PDF.
     *
     * For extended PDFs, returns @c pdf.expectedEvents(obs) multiplied by the
     * fraction of the total PDF integral that falls within the specified range.
     * For non-extended PDFs (or when @c expectedEvents() returns ≤ 0), returns
     * @c 1.0 as a safe fallback so callers can always multiply by the result.
     *
     * @param pdf  PDF to query.
     * @param obs  Observables; used as both the normalisation set and the
     *             domain for @c createIntegral().
     * @return     Expected events over the full domain, or @c 1.0 for
     *             non-extended PDFs.
     */
    double GetExpectedEvents(
        RooAbsPdf&       pdf,
        const RooArgSet& obs)
    {
        const double nGlobal = pdf.expectedEvents(&obs);
        return nGlobal > 0.0 ? nGlobal : 1.0;
    }
    
    /**
     * @brief Overload: restrict to a named range already set on every observable.
     *
     * The range named @p rangeName must already be installed on every observable
     * in @p obs before this function is called.
     *
     * @param pdf       PDF to query.
     * @param obs       Observables.
     * @param rangeName Named range covering the region of interest, or @c nullptr
     *                  to use the full domain (equivalent to the no-range overload).
     * @return          Expected events within the range, or @c 1.0 for
     *                  non-extended PDFs.
     */
    double GetExpectedEvents(
        RooAbsPdf&       pdf,
        const RooArgSet& obs,
        const char*      rangeName)
    {
        const double nGlobal = pdf.expectedEvents(&obs);
        if (nGlobal <= 0.0)
            return 1.0;
    
        if (!rangeName)
            return nGlobal;
    
        std::unique_ptr<RooAbsReal> fracIntg(
            pdf.createIntegral(obs,
                               RooFit::NormSet(obs),
                               RooFit::Range(rangeName)));
        return nGlobal * fracIntg->getVal();
    }
    
    /**
     * @brief Overload: range specified as explicit lower and upper bounds.
     *
     * Installs a temporary named range on the first observable in @p obs,
     * evaluates the integral, then restores the original state on exit.
     * Only valid for 1D PDF.
     *
     * @param pdf      PDF to query.
     * @param obs      Observables.
     * @param rangeLo  Lower bound of the integration range.
     * @param rangeHi  Upper bound of the integration range.
     * @return         Expected events within [rangeLo, rangeHi], or @c 1.0
     *                 for non-extended PDFs.
     */
    double GetExpectedEvents(
        RooAbsPdf&       pdf,
        const RooArgSet& obs,
        double           rangeLo,
        double           rangeHi)
    {
        const double nGlobal = pdf.expectedEvents(&obs);
        if (nGlobal <= 0.0)
            return 1.0;
    
        RooRealVar& var = *static_cast<RooRealVar*>(obs.first());
        RangeGuard guard(var, rangeLo, rangeHi, "expevt");
        std::unique_ptr<RooAbsReal> fracIntg(
            pdf.createIntegral(obs,
                               RooFit::NormSet(obs),
                               RooFit::Range("expevt")));
        return nGlobal * fracIntg->getVal();
    }

    /**
     * @brief Evaluate the expected event count (or normalised integral) of a PDF
     *        across a set of parameter configurations.
     *
     * Each entry in @p dataset is interpreted as a point in parameter space
     * (e.g. a nuisance-parameter variation). For each entry, the PDF parameters
     * are set from the dataset row and the integral of the PDF over @p observables
     * is computed, optionally restricted to a named range.
     *
     * Typical use case: assess how the expected event count within a given range
     * changes as nuisance parameters are shifted, e.g. when building uncertainty
     * bands or scanning a likelihood.
     *
     * @param pdf          PDF to integrate. Must depend on @p observables, and its
     *                     floating parameters must overlap with @p dataset.
     * @param dataset      Dataset of parameter configurations. Each row sets the
     *                     PDF parameters for one evaluation. The dataset variables
     *                     are expected to be parameters, not observables.
     * @param observables  Physical observables to integrate over. These must be
     *                     distinct from the dataset variables.
     * @param rangeName    Named range on @p observables to restrict the integral,
     *                     or @c nullptr to integrate over the full domain.
     * @param normalize    If @c true, return the normalised integral fraction.
     *                     If @c false (default), scale by @c expectedEvents() to
     *                     obtain an expected event count.
     * @return             Vector of length @c dataset->numEntries(), where entry
     *                     @c i is the integral (or event count) evaluated under
     *                     the parameter configuration of row @c i.
     */
    std::vector<double> GetExpectedEventsAcrossDataset(
        RooAbsPdf*        pdf,
        RooAbsData*       dataset,
        const RooArgSet*  observables,
        const char*       rangeName,
        bool              normalize = false)
    {
        const size_t numEntries = dataset->numEntries();
        std::vector<double> integrals(numEntries);
    
        // Physical observables to integrate over
        std::unique_ptr<RooArgSet> pdfObs(pdf->getObservables(observables));
        // PDF parameters to update from each dataset row
        std::unique_ptr<RooArgSet> pdfDataSetObs(pdf->getObservables(dataset->get()));
    
        for (size_t i = 0; i < numEntries; i++) {
            *pdfDataSetObs = *dataset->get(i);
            std::unique_ptr<RooAbsReal> intg(
                rangeName
                    ? pdf->createIntegral(*pdfObs,
                                          RooFit::NormSet(*pdfObs),
                                          RooFit::Range(rangeName))
                    : pdf->createIntegral(*pdfObs,
                                          RooFit::NormSet(*pdfObs)));
            double integral = intg->getVal();
            if (!normalize)
                integral *= pdf->expectedEvents(pdfObs.get());
            integrals[i] = integral;
        }
        return integrals;
    }
    
    /**
     * @brief Overload: integrates over the full observable domain.
     */
    std::vector<double> GetExpectedEventsAcrossDataset(
        RooAbsPdf*        pdf,
        RooAbsData*       dataset,
        const RooArgSet*  observables,
        bool              normalize = false)
    {
        return GetExpectedEventsAcrossDataset(pdf, dataset, observables, nullptr, normalize);
    }

    /**
     * @brief Overload: range specified as explicit lower and upper bounds.
     */
    std::vector<double> GetExpectedEventsAcrossDataset(
        RooAbsPdf*        pdf,
        RooAbsData*       dataset,
        const RooArgSet*  observables,
        double            rangeLo,
        double            rangeHi,
        bool              normalize = false)
    {
        std::unique_ptr<RooArgSet> pdfObs(pdf->getObservables(dataset->get()));
        RooRealVar* targetObs = static_cast<RooRealVar*>(pdfObs->first());
        RangeGuard guard(*targetObs, rangeLo, rangeHi, "rfutils_expevt");
        return GetExpectedEventsAcrossDataset(pdf, dataset, observables,
                                              "rfutils_expevt", normalize);
    }

    /**
     * @brief Evaluate a PDF at each observable point in a dataset.
     *
     * Uses @c createPlotProjection() for efficiency: the projection object is
     * constructed once and reused across all entries. The observable values are
     * updated per entry by directly setting the PDF's internal observable references.
     *
     * @note The result is not normalised by bin width.
     *
     * @param pdf        PDF to evaluate.
     * @param dataset    Dataset whose entries define the observable values.
     * @param normalize  If @c true (default), multiply by @c expectedEvents() so the
     *                   result represents an expected event density rather than a
     *                   normalised probability density.
     * @return           Vector of length @c dataset->numEntries() containing the
     *                   PDF value (times scale factor) at each entry.
     */
    std::vector<double> GetValuesAcrossObsDataset(RooAbsPdf* pdf,
                                                  RooAbsData* dataset,
                                                  bool normalize = true)
    {
        const size_t numEntries = dataset->numEntries();
        std::vector<double> values(numEntries);
        std::unique_ptr<RooArgSet> pdfObs(pdf->getObservables(dataset->get()));
        for (auto const& obs : *pdfObs)
            obs->recursiveRedirectServers(*pdfObs, false, false, false);
        RooArgSet projectedVars;
        RooArgSet* cloneSetRaw = nullptr;
        const RooAbsReal* projected = pdf->createPlotProjection(*pdfObs, projectedVars, cloneSetRaw);
        std::unique_ptr<RooArgSet> cloneSet(cloneSetRaw);
        const double scale_factor = normalize ? pdf->expectedEvents(pdfObs.get()) : 1.0;
        for (size_t i = 0; i < numEntries; i++) {
            // faster than
            // pdfObs->assignFast(*dataset->get(i));            
            for (auto const& x : *dataset->get(i))
                static_cast<RooRealVar*>(pdfObs->find(x->GetName()))
                    ->setVal(static_cast<const RooRealVar*>(x)->getVal());
            values[i] = projected->getVal() * scale_factor;
        }
        return values;
    }

    /**
     * @brief Recursively collect the leaf PDF components of a RooProdPdf.
     *
     * Traverses nested RooProdPdf objects depth-first and appends all non-product
     * leaf PDFs to @p components.
     *
     * @param pdf         Top-level RooProdPdf to decompose.
     * @param components  Output RooArgSet that receives the leaf components.
     *                    Must be non-null; existing contents are preserved.
     */
    void GetProdPdfBaseComponents(RooProdPdf* pdf, RooArgSet* components) {
        RooArgList pdfList = pdf->pdfList();
        
        // Handle single component case
        if (pdfList.size() == 1) {
            components->add(pdfList);
            return;
        }
        
        // Iterate through components using range-based for loop
        for (const auto& componentObj : pdfList) {
            const RooAbsArg* component = static_cast<const RooAbsArg*>(componentObj);
            
            // Check if component is a RooProdPdf
            if (std::string(component->ClassName()) == "RooProdPdf") {
                if (auto* nestedPdf = dynamic_cast<RooProdPdf*>(const_cast<RooAbsArg*>(component))) {
                    GetProdPdfBaseComponents(nestedPdf, components);
                }
            } else {
                components->add(*component);
            }
        }
    }

    } // namespace RooAbsPdf

    /**
     * @brief Build a RooCurve error band from a flat array of variation values.
     *
     * Each element of @p data is treated as a single-point RooCurve variation at
     * x = 0. The envelope is computed via @c RooCurve::makeErrorBand().
     *
     * @param centralCurve  Central-value curve used as the reference for the band.
     * @param data          Flat array of variation values.
     * @param Z             Coverage factor (default 1 → ~68% band).
     * @return              Heap-allocated RooCurve representing the error band.
     *                      The caller takes ownership.
     */
    RooCurve* CreateErrorBandFromArrayData(RooCurve* centralCurve,
                                            const std::vector<double>& data,
                                            const double& Z = 1)
    {
        std::vector<RooCurve*> variations;
        for (size_t i = 0; i < data.size(); i++){
            RooCurve *curve = new RooCurve();
            curve->addPoint(0, data[i]);
            variations.push_back(curve);
        }
        RooCurve *errorBand = centralCurve->makeErrorBand(variations, Z);
        for (auto* curve : variations) delete curve;
        return errorBand;
    }
    
    // Empty block: no code here depends on the ROOT version.
    #if ROOT_VERSION_CODE >= ROOT_VERSION(6,26,0)
    #endif

    /**
    * @brief Utility for computing expected bin contents from a RooAbsPdf.
    *
    * @details
    * PdfBinner converts a continuous RooAbsPdf into a flat array of expected
    * bin counts (or probabilities) for an arbitrary number of observables.
    *
    * ### Output layout
    * Results are returned as a flat vector in row-major (C) order, where the
    * last observable's index varies fastest:
    * @code
    *   flat = i[0]*S[0] + i[1]*S[1] + ... + i[N-1]
    *   S[k] = nBins[k+1] * nBins[k+2] * ... * nBins[N-1]
    * @endcode
    *
    * ### Binning
    * computeWithBinnings() reads one supplied binning per axis without
    * registering names on the observables. compute() uses the default
    * binning or a name shared across all observables.
    * @code
    *   x.setBinning(RooBinning(50, 0., 10.), "fit");
    *   y.setBinning(RooBinning(30, -1., 1.), "fit");
    *   RooArgSet obs(x, y);
    *   auto result = PdfBinner::compute(pdf, obs, "fit");
    * @endcode
    *
    * If a named binning is specified it must exist on every observable in the
    * set. PdfBinner validates this and throws std::invalid_argument if any
    * observable is missing the requested name (RooRealVar::getBinning() would
    * otherwise silently fall back to the default, producing wrong results).
    *
    * ### Axis ordering
    * The axis ordering in the output follows the iteration order of the
    * RooArgSet passed to compute(). RooArgSet does not guarantee a specific
    * ordering, so pass the same RooArgSet instance to binCounts() to obtain
    * per-dimension counts that are guaranteed to match the output layout.
    *
    * ### Index utilities
    * Use binCounts() and flatIndex() to map between multi-indices and positions
    * in the result vector:
    * @code
    *   auto counts = PdfBinner::binCounts(obs, "fit");   // e.g. {50, 30}
    *   double v    = result[PdfBinner::flatIndex({i, j}, counts)];
    * @endcode
    *
    * ### Thread safety
    * PdfBinner mutates observable values and ranges during evaluation and is
    * not thread-safe with respect to shared RooRealVar or RooAbsPdf objects.
    */
    class PdfBinner {
    public:

        // -----------------------------------------------------------------------
        // Integration method
        // -----------------------------------------------------------------------

        /**
        * @enum Method
        * @brief Strategy for approximating the integral of the PDF over each bin.
        *
        * | Method  | Evals/bin | Accuracy              | Notes                               |
        * |---------|-----------|-----------------------|-------------------------------------|
        * | Center  | 1         | O(h^2) rectangle rule | Fastest; acceptable for narrow bins |
        * | Simpson | 3^N       | O(h^4) per axis       | Good balance; recommended default   |
        * | Exact   | adaptive  | Numerical/analytical  | Uses RooFit integrator; slowest     |
        *
        * For `Exact`, RooFit dispatches to an analytical integral when one is
        * registered for the PDF type (e.g. RooGaussian), making it both the
        * most accurate and often faster than expected for standard PDFs.
        */
        enum class Method {
            Center,  ///< Bin-center evaluation (rectangle rule). 1 eval/bin.
            Simpson, ///< N-D tensor-product Simpson 1/3 rule. 3^N evals/bin.
            Exact    ///< Full RooFit numerical/analytical integration per bin.
        };

        // -----------------------------------------------------------------------
        // Primary API
        // -----------------------------------------------------------------------

        /**
         * @brief Compute expected bin contents for any number of observables.
         *
         * @param pdf             PDF to evaluate. Must depend on all variables in @p obs.
         * @param obs             Observables defining the binning axes.
         * @param binningName     Named binning to retrieve from each RooRealVar via
         *                        getBinning(binningName). Pass empty string to use each
         *                        variable's default binning.
         * @param method          Integration strategy (see Method).
         * @param scaleByExpected If @c true and the PDF is extended, multiply all bin
         *                        contents by the expected number of events within the
         *                        binning range (i.e. pdf.expectedEvents() × fraction of
         *                        PDF integral covered by the binning). For non-extended
         *                        PDFs the fallback is @c 1.0, so the result remains a
         *                        probability density integrated over each bin.
         * @param scaleFactor     Additional multiplicative scale applied after the
         *                        expected-events factor. Use @c 1.0 for no extra scaling.
         *
         * @return Flat row-major vector of length @c prod(nBins[k]).
         *
         * @throws std::invalid_argument if @p obs is empty, contains a non-RooRealVar
         *         object, any variable has fewer than 2 edges, or a requested named
         *         binning does not exist on a variable.
         */
        static std::vector<double> compute(
            RooAbsPdf&         pdf,
            RooArgSet&         obs,
            const std::string& binningName,
            Method             method          = Method::Simpson,
            bool               scaleByExpected = false,
            double             scaleFactor     = 1.0)
        {
            validateObservables(obs);
            const char* bname = binningName.empty() ? nullptr : binningName.c_str();
            std::vector<const RooAbsBinning*> binnings;
            binnings.reserve(obs.size());
            for (const auto* arg : obs) {
                const auto* var = static_cast<const RooRealVar*>(arg);
                if (bname && !var->hasBinning(bname)) {
                    throw std::invalid_argument(
                        std::string("PdfBinner: observable '") + arg->GetName()
                        + "' has no binning named '" + binningName + "'.");
                }
                binnings.push_back(&var->getBinning(bname));
            }
            return evaluate(pdf, obs, binnings, method, scaleByExpected, scaleFactor);
        }

        /**
         * @brief Evaluate the PDF with one borrowed binning per observable.
         *
         * Supply @p binnings in the iteration order of @p obs and keep them
         * alive for the duration of this call. Evaluation and scaling follow
         * compute().
         * @throws std::invalid_argument for invalid observables, a binning
         *         count mismatch, a null binning or a binning with no bins.
         */
        static std::vector<double> computeWithBinnings(
            RooAbsPdf& pdf,
            RooArgSet& obs,
            const std::vector<const RooAbsBinning*>& binnings,
            Method method = Method::Simpson,
            bool scaleByExpected = false,
            double scaleFactor = 1.0)
        {
            validateObservables(obs);
            if (binnings.size() != obs.size()) {
                throw std::invalid_argument(
                    "PdfBinner: expected one binning per observable.");
            }
            for (const auto* binning : binnings) {
                if (!binning) {
                    throw std::invalid_argument("PdfBinner: null binning.");
                }
            }
            return evaluate(pdf, obs, binnings, method, scaleByExpected, scaleFactor);
        }

        static std::vector<double> compute(
            RooAbsPdf& pdf,
            RooArgSet& obs,
            Method     method          = Method::Simpson,
            bool       scaleByExpected = false,
            double     scaleFactor     = 1.0)
        {
            return compute(pdf, obs, /*binningName=*/"", method, scaleByExpected, scaleFactor);
        }

        // -----------------------------------------------------------------------
        // Index utilities
        // -----------------------------------------------------------------------

        /**
        * @brief Return the per-dimension bin counts for a given observable set.
        *
        * Always pass the same RooArgSet instance used in compute() to guarantee
        * that the returned counts match the axis ordering of the result vector:
        * @code
        *   auto counts = PdfBinner::binCounts(obs, "fit");
        *   double v    = result[PdfBinner::flatIndex({iX, iY}, counts)];
        * @endcode
        *
        * @param obs         The same RooArgSet passed to compute().
        * @param binningName Named binning, or @c nullptr for the default.
        * @return Per-dimension bin counts in RooArgSet iteration order.
        *
        * @throws std::invalid_argument if @p obs contains a non-RooRealVar.
        */
        static std::vector<size_t> binCounts(
            const RooArgSet& obs,
            const std::string& binningName = "")
        {
            const char* bname = binningName.empty() ? nullptr : binningName.c_str();
            std::vector<size_t> counts;
            counts.reserve(obs.size());
            for (const RooAbsArg* arg : obs) {
                const auto* v = dynamic_cast<const RooRealVar*>(arg);
                if (!v) throw std::invalid_argument(
                    std::string("PdfBinner: non-RooRealVar in obs: ") + arg->GetName());
                counts.push_back(
                    static_cast<size_t>(v->getBinning(bname).numBins()));
            }
            return counts;
        }

        /**
        * @brief Convert a per-dimension bin index vector to a flat result index.
        *
        * Uses row-major ordering: the last dimension varies fastest.
        *
        * @param idx    Per-dimension bin indices, same axis order as compute().
        * @param nBins  Per-dimension bin counts, e.g. from binCounts().
        * @return       Index into the vector returned by compute().
        */
        static size_t flatIndex(
            const std::vector<size_t>& idx,
            const std::vector<size_t>& nBins)
        {
            size_t flat = 0, stride = 1;
            for (size_t k = nBins.size(); k-- > 0; ) {
                flat   += idx[k] * stride;
                stride *= nBins[k];
            }
            return flat;
        }

    private:
        static void validateObservables(const RooArgSet& obs) {
            if (obs.empty()) {
                throw std::invalid_argument("PdfBinner: obs must be non-empty.");
            }
            for (const auto* arg : obs) {
                if (!dynamic_cast<const RooRealVar*>(arg)) {
                    throw std::invalid_argument(
                        std::string("PdfBinner: non-RooRealVar in obs: ") + arg->GetName());
                }
            }
        }

        static std::vector<double> evaluate(
            RooAbsPdf& pdf,
            RooArgSet& obs,
            const std::vector<const RooAbsBinning*>& binnings,
            Method method,
            bool scaleByExpected,
            double scaleFactor)
        {
            if (obs.size() == 1) {
                return compute1D(
                    pdf, obs, *binnings.front(), method, scaleByExpected, scaleFactor);
            }
            return computeND(pdf, obs, binnings, method, scaleByExpected, scaleFactor);
        }

        // -----------------------------------------------------------------------
        // 1D fast path
        // -----------------------------------------------------------------------

        static std::vector<double> compute1D(
            RooAbsPdf&  pdf,
            RooArgSet&  obs,
            const RooAbsBinning& binning,
            Method      method,
            bool        scaleByExpected,
            double      scaleFactor)
        {
            RooRealVar& var = *static_cast<RooRealVar*>(obs.first());
        
            const int nb = binning.numBins();
            if (nb < 1)
                throw std::invalid_argument(
                    std::string("PdfBinner: observable '") + var.GetName()
                    + "' has fewer than 2 edges.");
        
            const double* arr = binning.array();
            const std::vector<double> edges(arr, arr + nb + 1);
            const size_t nBins = static_cast<size_t>(nb);
        
            MsgSilenceGuard silence({RooFit::MsgTopic::Eval});
            RangeGuard normRange(var, edges.front(), edges.back(), "pdfbinner_norm");
            CacheDisableGuard noCache(pdf);
        
            const double nEff = scaleFactor
                              * (scaleByExpected
                                     ? AbsPdf::GetExpectedEvents(pdf, obs)
                                     : 1.0);
        
            std::vector<double> result(nBins);
        
            switch (method) {
        
            case Method::Center:
                for (size_t i = 0; i < nBins; ++i) {
                    const double lo = edges[i], hi = edges[i + 1];
                    var.setVal(0.5 * (lo + hi));
                    result[i] = pdf.getVal(obs) * (hi - lo) * nEff;
                }
                break;
        
            case Method::Simpson:
                for (size_t i = 0; i < nBins; ++i) {
                    const double lo  = edges[i], hi = edges[i + 1];
                    const double mid = 0.5 * (lo + hi);
                    const double w   = (hi - lo) / 6.0;
                    var.setVal(lo);  const double fLo  = pdf.getVal(obs);
                    var.setVal(mid); const double fMid = pdf.getVal(obs);
                    var.setVal(hi);  const double fHi  = pdf.getVal(obs);
                    result[i] = w * (fLo + 4.0 * fMid + fHi) * nEff;
                }
                break;
        
            case Method::Exact: {
                RangeGuard binRange(var, edges.front(), edges.back(), "pdfbinner_bin");
                std::unique_ptr<RooAbsReal> intg(
                    pdf.createIntegral(obs,
                                       RooFit::NormSet(obs),
                                       RooFit::Range("pdfbinner_bin")));
                for (size_t i = 0; i < nBins; ++i) {
                    var.setRange("pdfbinner_bin", edges[i], edges[i + 1]);
                    result[i] = intg->getVal() * nEff;
                }
                break;
            }
            }
            return result;
        }

        static std::vector<double> computeND(
            RooAbsPdf&  pdf,
            RooArgSet&  obs,
            const std::vector<const RooAbsBinning*>& binnings,
            Method      method,
            bool        scaleByExpected,
            double      scaleFactor)
        {
            const size_t N = obs.size();
        
            std::vector<double> allEdges;
            std::vector<size_t> edgeOffsets(N + 1, 0);
            std::vector<size_t> nBins(N);
        
            {
                size_t k = 0;
                for (const RooAbsArg* arg : obs) {
                    const auto& b  = *binnings[k];
                    const int   nb = b.numBins();
                    if (nb < 1) throw std::invalid_argument(
                        std::string("PdfBinner: observable '") + arg->GetName()
                        + "' has fewer than 2 edges.");
                    const double* arr = b.array();
                    allEdges.insert(allEdges.end(), arr, arr + nb + 1);
                    nBins[k]           = static_cast<size_t>(nb);
                    edgeOffsets[k + 1] = edgeOffsets[k] + nBins[k] + 1;
                    ++k;
                }
            }
        
            MsgSilenceGuard silence({RooFit::MsgTopic::Eval});
        
            static const std::string normRangeName = "pdfbinner_norm";
            std::vector<RangeGuard> normRanges;
            normRanges.reserve(N);
            {
                size_t k = 0;
                for (RooAbsArg* arg : obs) {
                    normRanges.emplace_back(*static_cast<RooRealVar*>(arg),
                                            allEdges[edgeOffsets[k]],
                                            allEdges[edgeOffsets[k + 1] - 1],
                                            normRangeName);
                    ++k;
                }
            }
        
            // Row-major strides.
            std::vector<size_t> strides(N);
            size_t total = 1;
            for (size_t k = N; k-- > 0; ) { strides[k] = total; total *= nBins[k]; }
        
            const double nEff = scaleFactor
                              * (scaleByExpected
                                     ? AbsPdf::GetExpectedEvents(pdf, obs)
                                     : 1.0);
            std::vector<double> result(total);
            CacheDisableGuard noCache(pdf);
        
            switch (method) {

            case Method::Center:
                for (size_t flat = 0; flat < total; ++flat) {
                    double volume = 1.0;
                    size_t tmp = flat, k = 0;
                    for (RooAbsArg* arg : obs) {
                        const size_t binK = tmp / strides[k]; tmp %= strides[k];
                        const double lo   = allEdges[edgeOffsets[k] + binK    ];
                        const double hi   = allEdges[edgeOffsets[k] + binK + 1];
                        static_cast<RooRealVar*>(arg)->setVal(0.5 * (lo + hi));
                        volume *= hi - lo;
                        ++k;
                    }
                    result[flat] = pdf.getVal(obs) * volume * nEff;
                }
                break;
                
            case Method::Simpson: {
                static constexpr double W[3] = {1.0, 4.0, 1.0};
                const size_t nPts  = ipow(3, N);
                const double scale = nEff / static_cast<double>(ipow(6, N));
        
                std::vector<std::array<double, 3>> stencil(N);
                std::vector<RooRealVar*> obsVec;
                obsVec.reserve(N);
                for (RooAbsArg* arg : obs)
                    obsVec.push_back(static_cast<RooRealVar*>(arg));
        
                for (size_t flat = 0; flat < total; ++flat) {
                    double volume = 1.0;
                    size_t tmp = flat;
                    for (size_t k = 0; k < N; ++k) {
                        const size_t binK = tmp / strides[k]; tmp %= strides[k];
                        const double lo   = allEdges[edgeOffsets[k] + binK    ];
                        const double hi   = allEdges[edgeOffsets[k] + binK + 1];
                        stencil[k] = {lo, 0.5 * (lo + hi), hi};
                        volume    *= hi - lo;
                    }
                    double sum = 0.0;
                    for (size_t p = 0; p < nPts; ++p) {
                        double w = 1.0;
                        size_t ptTmp = p;
                        for (size_t k = N; k-- > 0; ) {
                            const size_t s = ptTmp % 3; ptTmp /= 3;
                            w *= W[s];
                            obsVec[k]->setVal(stencil[k][s]);
                        }
                        sum += w * pdf.getVal(obs);
                    }
                    result[flat] = volume * scale * sum;
                }
                break;
            }
        
            // The Exact method constructs its per-bin integral over "pdfbinner_bin",
            // which is a separate range mutated each iteration. The normalisation
            // range "pdfbinner_norm" (already installed above) remains untouched
            // and continues to serve as the NormSet range for the integral object.
            case Method::Exact: {
                static const std::string binRangeName = "pdfbinner_bin";
        
                std::vector<RangeGuard> binRanges;
                binRanges.reserve(N);
                {
                    size_t k = 0;
                    for (RooAbsArg* arg : obs) {
                        binRanges.emplace_back(*static_cast<RooRealVar*>(arg),
                                               allEdges[edgeOffsets[k]],
                                               allEdges[edgeOffsets[k + 1] - 1],
                                               binRangeName);
                        ++k;
                    }
                }
        
                std::unique_ptr<RooAbsReal> intg(
                    pdf.createIntegral(obs,
                                       RooFit::NormSet(obs),
                                       RooFit::Range(binRangeName.c_str())));
        
                for (size_t flat = 0; flat < total; ++flat) {
                    size_t tmp = flat, k = 0;
                    for (RooAbsArg* arg : obs) {
                        const size_t binK = tmp / strides[k]; tmp %= strides[k];
                        static_cast<RooRealVar*>(arg)->setRange(binRangeName.c_str(),
                                                     allEdges[edgeOffsets[k] + binK    ],
                                                     allEdges[edgeOffsets[k] + binK + 1]);
                        ++k;
                    }
                    result[flat] = intg->getVal() * nEff;
                }
                break;
            }
            } // switch
        
            return result;
        }

        // -----------------------------------------------------------------------
        // RAII: disable RooFit node caching during evaluation
        // -----------------------------------------------------------------------

        /**
        * @struct CacheDisableGuard
        * @brief Sets the entire PDF graph to ADirty mode for its lifetime.
        *
        * RooFit caches intermediate node values using a dirty-flag system.
        * When observables are stepped manually through evaluation points the
        * dirty flags are not automatically propagated through the whole graph,
        * causing sub-nodes to return stale cached values. This guard forces
        * every node to re-evaluate on each getVal() call and restores the
        * original mode on destruction.
        */
        struct CacheDisableGuard {
            RooAbsPdf& pdf;
            explicit CacheDisableGuard(RooAbsPdf& p) : pdf(p) {
                pdf.setOperMode(RooAbsArg::ADirty, /*recurse=*/true);
            }
            ~CacheDisableGuard() {
                pdf.setOperMode(RooAbsArg::Auto, /*recurse=*/true);
            }
        };

        // -----------------------------------------------------------------------
        // Compile-time integer exponentiation
        // -----------------------------------------------------------------------

        /// Returns base^exp, evaluated at compile time when arguments are constant.
        static constexpr size_t ipow(size_t base, size_t exp) noexcept {
            size_t r = 1;
            for (size_t i = 0; i < exp; ++i) r *= base;
            return r;
        }
    };
} // namespace RooFitUtils


#endif
