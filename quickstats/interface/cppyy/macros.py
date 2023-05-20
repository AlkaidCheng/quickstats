from typing import List, Optional

from .core import cpp_define

CPP_MACROS = \
{
   "VecUtils":
    """
    namespace VecUtils{
        template <typename T>
        std::vector<T> as_vector(const T* data, size_t size) {
            return std::vector<T>(data, data + size);
        }
        template <typename T>
        void* as_pointer(std::vector<T> data) {
             T* result = new T[data.size()];
             std::copy(data.begin(), data.end(), result);
             return result;
         }
    };
    """
}

SUPPLEMENTARY_CPP_MACROS = \
{
   "XGBoostUtils": 
    """
    #include "xgboost/c_api.h"
    #include <vector>
    #include <string>
    #include <iostream>
    namespace XGBoostUtils{
        class XGBoostHandle {
            public:
                XGBoostHandle(const std::string &model_path, bool multithread=false){
                    // load xgboost model
                    m_booster = std::unique_ptr<BoosterHandle>(new BoosterHandle());
                    XGBoosterCreate(0, 0, m_booster.get());
                    XGBoosterLoadModel(*m_booster.get(), model_path.c_str());
                    // control multithreading
                    if (!multithread)
                        XGBoosterSetParam(*m_booster.get(), "nthread", "1");
                }
                
                std::vector<float> getWeightsFromDMatrix(std::vector<float> &vars, const int &size=1){
                    const int nvars = vars.size();
                    std::vector<float> weights = getWeightsFromDMatrix(vars.data(), nvars, size);
                    return weights;
                }
                
                std::vector<float> getWeightsFromDMatrix(float* vars, const int nvars, const int &size=1){
                    DMatrixHandle dmat;
                    XGDMatrixCreateFromMat(vars, size, nvars, -1, &dmat);
                    bst_ulong out_len;
                    const float *f;
                    XGBoosterPredict(*m_booster.get(), dmat, 0, 0, 1, &out_len, &f);
                    XGDMatrixFree(dmat);
                    std::vector<float> weights(size);
                    weights.assign(f, f + size);
                    return weights;
                }
                
                std::vector<float> getWeightsFromDense(std::vector<float> &vars, const int &size=1){
                    const int nvars = vars.size();
                    std::vector<float> weights = getWeightsFromDense(vars.data(), nvars, size);
                    return weights;
                }

                std::vector<float> getWeightsFromDense(float* vars, const int nvars, const int &size=1){
                    const char str_format[] = "{\\"data\\": [%lu, true], \\"shape\\": [%lu, %lu], "
                                              "\\"typestr\\": \\"<f4\\", \\"version\\": 3}";
                    const char config[] = "{\\"type\\": 0, \\"training\\": false, \\"iteration_begin\\": 0, "
                                          "\\"iteration_end\\": 0, \\"strict_shape\\": true, \\"cache_id\\": 0"
                                          ", \\"missing\\": NaN}";
                    char array_interface[256];
                    memset(array_interface, '\\0', sizeof(array_interface));
                    sprintf(array_interface, str_format, (size_t) vars, (size_t)size, (size_t)nvars);
                    const float *f;
                    bst_ulong out_len;
                    uint64_t const *out_shape;
                    XGBoosterPredictFromDense(*m_booster.get(), array_interface, config, NULL,
                                              &out_shape, &out_len, &f);
                    std::vector<float> weights(size);
                    weights.assign(f, f + size);
                    return weights;
                }
            private:
                std::unique_ptr<BoosterHandle> m_booster;
        };
        
        std::vector<float> getXGBoostWeightsFromDMatrix(XGBoostHandle & handle, std::vector<float> &vars, const int &size=1){
            std::vector<float> result = handle.getWeightsFromDMatrix(vars, size);
            return result;
        }
        
        std::vector<float> getXGBoostWeightsFromDense(XGBoostHandle & handle, std::vector<float> &vars, const int &size=1){
            std::vector<float> result = handle.getWeightsFromDense(vars, size);
            return result;
        }
    };
    """
}

def load_macro(macro_name:str):
    expression = CPP_MACROS.get(macro_name, None)
    if expression is None:
        raise ValueError(f"`{macro_name}` is not a built-in quickstats cpp macro."
                         " Available macros are: {}".format(",".join(list(CPP_MACROS))))
    cpp_define(expression, macro_name)

def load_macros(macro_names:Optional[List[str]]=None):
    if macro_names is None:
        macro_names = list(CPP_MACROS)
    for macro_name in macro_names:
        load_macro(macro_name)