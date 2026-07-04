#ifndef __QSROOTMACROS_THISTUTILS__
#define __QSROOTMACROS_THISTUTILS__

#include <vector>

#include "RooHistError.h"

namespace THistUtils{
    template<typename T>
    std::vector<double> GetPoissonError(const std::vector<T> data, const double& nSigma=1, bool offset=true){
        Double_t ym, yp;
        auto inst = RooHistError::instance();
        const int data_size = data.size();
        std::vector<double> result(2*data_size);
        for (size_t i = 0; i < data_size; i++){
            if (Int_t(data[i] + 0.5) == 0) {
                ym = 0;
                double beta = ROOT::Math::erf(nSigma / sqrt(2.0));
                double alpha = 1 - beta;
                yp = ROOT::Math::gamma_quantile_c(alpha / 2., 1, 1);
            }
            else {
                inst.getPoissonInterval(Int_t(data[i] + 0.5), ym, yp, nSigma);
            }
            result[i] = ym;
            result[data_size + i] = yp;
        }
        if (offset){
            for (size_t i = 0; i < data_size; i++){
                result[i] = data[i] - result[i];
                result[data_size + i] = result[data_size + i] - data[i];
            }
        }
        return result;
    }
};

#endif