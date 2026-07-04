#ifndef __QSROOTMACROS_TFUTILS__
#define __QSROOTMACROS_TFUTILS__

namespace TF1Utils {
    std::vector<double> GetRandomArray(TF1* f, const int &size, const double &xmin, const double &xmax){
        std::vector<double> result(size);
        for (size_t i = 0; i < size; i++)
            result[i] = f->GetRandom(xmin, xmax);
        return result;
    }
    std::vector<double> GetRandomArray(TF1* f, const int &size){
        std::vector<double> result(size);
        for (size_t i = 0; i < size; i++)
            result[i] = f->GetRandom();
        return result;
    }
}; 

#endif