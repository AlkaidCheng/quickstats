from typing import Optional, Union, List, Dict

from quickstats import semistaticmethod, AbstractObject, cached_import, root_version
from quickstats.utils.common_utils import combine_dict
from quickstats.utils.root_utils import load_macro

class ROOTObject(AbstractObject):   
    
    _DEFAULT_ROOT_CONFIG_ = {
        "SetBatch" : True,
        "TH1Sumw2" : None
    }
    
    _DEFAULT_ROOFIT_CONFIG_ = {
        "GlobalKillBelow"     : "ERROR",
        "MinimizerPrintLevel" : -1,
        "RemoveMessage"       : {
            "NumIntegration" : True,
            "Fitting"        : True,
            "Minimization"   : True,
            "InputArguments" : True,
            "Eval"           : True
        }
    }     
    
    _REQUIRE_CONFIG_ = {
        "ROOT"  : False,
        "RooFit": False
    }
    
    def __init__(self, root_config:Optional[Dict]=None,
                 roofit_config:Optional[Dict]=None,
                 verbosity:str="INFO"):
        super().__init__(verbosity=verbosity)
        self._root_config   = combine_dict(self._DEFAULT_ROOT_CONFIG_, root_config)
        self._roofit_config = combine_dict(self._DEFAULT_ROOFIT_CONFIG_, roofit_config)
        
        self._initialize()

    def remove_message_topic_from_stream(
        self,
        streams: Optional[List["ROOT.RooMsgService.Stream"]] = None,
        topic_names: Optional[List[str]] = None
    ) -> None:
        ROOT = cached_import("ROOT")
        if streams is None:
            nstream = ROOT.RooMsgService.instance().numStreams()
            streams = [ROOT.RooMsgService.instance().getStream(i) for i in range(nstream)]
        if topic_names is None:
            topic_names = [topic_name for topic_name, do_remove in 
                           self._roofit_config["RemoveMessage"].items()
                           if do_remove]
        if root_version >= (6, 38, 0):
            name_map = {
                'NumIntegration': 'NumericIntegration'
            }
            topic_names = [name_map.get(name, name) for name in topic_names]
            
        topics = []
        for topic_name in topic_names:
            if not hasattr(ROOT.RooFit.MsgTopic, topic_name):
                self.stdout.warning(f'Invalid RooFit message topic "{topic_name}".')
                continue
            topic = getattr(ROOT.RooFit.MsgTopic, topic_name)
            topics.append(topic)
        for stream in streams:
            for topic in topics:
                try:
                    stream.removeTopic(topic)
                except Exception:
                    self.stdout.warning(f'Failed to remove message topic "{topic}" from stream.')
    
    def configure_roofit(self):
        ROOT = cached_import("ROOT")
        if "MinimizerPrintLevel" in  self._roofit_config:
            ROOT.Math.MinimizerOptions.SetDefaultPrintLevel(self._roofit_config["MinimizerPrintLevel"])
        if "RemoveMessage" in self._roofit_config:
            self.remove_message_topic_from_stream()
        if "GlobalKillBelow" in self._roofit_config:
            try:
                kill_level = self._roofit_config["GlobalKillBelow"]
                roofit_kill_level = getattr(ROOT.RooFit, kill_level)
                ROOT.RooMsgService.instance().setGlobalKillBelow(roofit_kill_level)
            except Exception:
                self.stdout.warning(f'Failed to set RooFit global kill below "{kill_level}"')
                
    def configure_root(self):
        ROOT = cached_import("ROOT") 
        set_batch = self._root_config.get("SetBatch", None)
        if set_batch is not None:
            ROOT.gROOT.SetBatch(set_batch)
        th1_sumw2 = self._root_config.get("TH1Sumw2", None)
        if th1_sumw2 is not None:
            ROOT.TH1.SetDefaultSumw2(th1_sumw2)
            
    def _initialize(self):
        if self._REQUIRE_CONFIG_["ROOT"]:
            self.configure_root()
        if self._REQUIRE_CONFIG_["RooFit"]:
            self.configure_roofit()
            
    @semistaticmethod
    def load_extension(self, name:str):
        ROOT = cached_import("ROOT")
        result = load_macro(name)
        if (result is not None) and hasattr(ROOT, name):
            self.stdout.info(f'Loaded extension module "{name}"')            