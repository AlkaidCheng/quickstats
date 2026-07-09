from typing import Optional, Union, Any

from quickstats.utils.common_utils import combine_dict
from quickstats.plots import AbstractPlot

class CollectiveDataPlot(AbstractPlot):

    def __init__(self, collective_data:dict[str, Any],
                 plot_options:Optional[dict[str, dict]]=None,
                 label_map:Optional[dict[str, str]]=None,
                 color_pallete:Optional[dict]=None,
                 color_cycle:Optional[dict]=None,
                 styles:Optional[Union[dict, str]]=None,
                 analysis_label_options:Optional[Union[dict, str]]=None,
                 figure_index:Optional[int]=None,
                 config:Optional[dict]=None):

        super().__init__(color_pallete=color_pallete,
                         color_cycle=color_cycle,
                         label_map=label_map,
                         styles=styles,
                         analysis_label_options=analysis_label_options,
                         figure_index=figure_index,
                         config=config)

        self.set_data(collective_data)
        self.plot_options = combine_dict({}, plot_options)

    def set_data(self, collective_data:dict[str, Any]):
        if not isinstance(collective_data, dict):
            raise ValueError("data collection must be contained in a dictionary")
        resolved_data = {}
        for label, data in collective_data.items():
            resolved_data[label] = self.parse_data(data)
        self.collective_data = resolved_data

    @classmethod
    def parse_data(cls, data:Any):
        return data
