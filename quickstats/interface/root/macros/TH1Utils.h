#ifndef __QSROOTMACROS_TH1UTILS__
#define __QSROOTMACROS_TH1UTILS__

namespace TH1Utils {

    template<typename T>
    std::vector<T> GetBinErrorArray(TH1* h, const size_t &underflow_bin=0, const size_t & overflow_bin=0)
    {
        const size_t n_bin = h->GetNbinsX();
        std::vector<T> result;
        result.reserve(n_bin);
        const size_t bin_min = 1 - underflow_bin;
        const size_t bin_max = n_bin + overflow_bin;
        for (size_t bin_index = bin_min; bin_index <= bin_max; bin_index++)
            result.push_back(h->GetBinError(bin_index));
        return result;
    }

    template<typename T>
    std::vector<T> GetBinErrorUpArray(TH1* h, const size_t &underflow_bin=0, const size_t & overflow_bin=0)
    {
        const size_t n_bin = h->GetNbinsX();
        std::vector<T> result;
        result.reserve(n_bin);
        const size_t bin_min = 1 - underflow_bin;
        const size_t bin_max = n_bin + overflow_bin;
        for (size_t bin_index = bin_min; bin_index <= bin_max; bin_index++)
            result.push_back(h->GetBinErrorUp(bin_index));
        return result;
    }

    template<typename T>
    std::vector<T> GetBinErrorLowArray(TH1* h, const size_t &underflow_bin=0, const size_t & overflow_bin=0)
    {
        const size_t n_bin = h->GetNbinsX();
        std::vector<T> result;
        result.reserve(n_bin);
        const size_t bin_min = 1 - underflow_bin;
        const size_t bin_max = n_bin + overflow_bin;
        for (size_t bin_index = bin_min; bin_index <= bin_max; bin_index++)
            result.push_back(h->GetBinErrorLow(bin_index));
        return result;
    }

    template<typename T>
    std::vector<T> GetBinCenterArray(TH1* h, const size_t &underflow_bin=0, const size_t & overflow_bin=0)
    {
        const size_t n_bin = h->GetNbinsX();
        std::vector<T> result;
        result.reserve(n_bin);
        const size_t bin_min = 1 - underflow_bin;
        const size_t bin_max = n_bin + overflow_bin;
        for (size_t bin_index = bin_min; bin_index <= bin_max; bin_index++)
            result.push_back(h->GetBinCenter(bin_index));
        return result;
    }

    template<typename T>
    std::vector<T> GetBinContentArray(TH1* h, const size_t &underflow_bin=0, const size_t & overflow_bin=0)
    {
        const size_t n_bin = h->GetNbinsX();
        std::vector<T> result;
        result.reserve(n_bin);
        const size_t bin_min = 1 - underflow_bin;
        const size_t bin_max = n_bin + overflow_bin;
        for (size_t bin_index = bin_min; bin_index <= bin_max; bin_index++)
            result.push_back(h->GetBinContent(bin_index));
        return result;
    }
  
    template<typename T>
    std::vector<T> GetBinWidthArray(TH1* h, const size_t &underflow_bin=0, const size_t & overflow_bin=0)
    {
        const size_t n_bin = h->GetNbinsX();
        std::vector<T> result;
        result.reserve(n_bin);
        const size_t bin_min = 1 - underflow_bin;
        const size_t bin_max = n_bin + overflow_bin;
        for (size_t bin_index = bin_min; bin_index <= bin_max; bin_index++)
            result.push_back(h->GetBinWidth(bin_index));
        return result;
    }

    template<typename T>
    std::vector<T> GetBinLowEdgeArray(TH1* h, const size_t &underflow_bin=0, const size_t & overflow_bin=0)
    {
        const size_t n_bin = h->GetNbinsX();
        std::vector<T> result;
        result.reserve(n_bin);
        const size_t bin_min = 1 - underflow_bin;
        // the + 1 is because number of bin low edges = number of bins + 1
        const size_t bin_max = n_bin + overflow_bin + 1;
        for (size_t bin_index = bin_min; bin_index <= bin_max; bin_index++)
            result.push_back(h->GetBinLowEdge(bin_index));
        return result;
    }
    
    template<typename T>
    int FindBinIndexByBinEdge(TH1* h, const T &bin_edge, const double &epsilon=1e-6)
    {
        const T first_edge = h->GetBinLowEdge(1);
        if ((bin_edge < first_edge) && abs(bin_edge - first_edge) > epsilon)
            return 0;
        auto nbins = h->GetNbinsX();
        const T last_edge = h->GetBinLowEdge(nbins);
        if ((bin_edge > last_edge) && abs(bin_edge - last_edge) > epsilon)
            return nbins + 1;
        for (size_t i = 1; i < nbins + 1; i++){
            const T edge_i = h->GetBinLowEdge(i);
            if (abs(bin_edge - edge_i) < epsilon)
                return i;
        }
        return -1;
    }

}; 

#endif