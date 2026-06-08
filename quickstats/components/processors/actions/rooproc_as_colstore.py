from typing import Optional, List

from .rooproc_output_action import RooProcOutputAction
from .auxiliary import register_action

from quickstats import module_exists
from quickstats.utils.common_utils import is_valid_file
from quickstats.utils.data_conversion import ConversionMode
from quickstats.interface.root import RDataFrameBackend

@register_action
class RooProcAsColStore(RooProcOutputAction):
    
    NAME = "AS_COLSTORE"
    
    def _execute(self, rdf:"ROOT.RDataFrame", processor:"quickstats.RooProcessor", **params):
        import colstore as cs
        filename = params['filename']
        if processor.cache and is_valid_file(filename):
            processor.stdout.info(f'Cached output from "{filename}".')
            return rdf, processor
        processor.stdout.info(f'Writing output to "{filename}".')
        columns = params.get('columns', None)
        exclude = params.get('exclude', None)
        save_columns = self.resolve_columns(rdf, processor, columns=columns,
                                            exclude=exclude,
                                            mode="REMOVE_NON_STANDARD_TYPE")
        array = rdf.AsNumpy(save_columns)
        self.makedirs(filename)
        cs.store(array, filename)
        return rdf, processor