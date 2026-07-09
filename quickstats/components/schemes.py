from quickstats import enhanced_dataclass
from dataclasses import field

@enhanced_dataclass
class WorkspaceNamingScheme:

        ConditionalGlobs : str = field(
        default='conditionalGlobs_{mu}',
        metadata={
            'description': 'Global observables at conditional POI value of `mu`.'
        }
    )

        ConditionalNuis : str = field(
        default='conditionalNuis_{mu}',
        metadata={
            'description': 'Nuisance parameters at conditional POI value of `mu`.'
        }
    )

        NominalGlobs : str = field(
        default='nominalGlobs',
        metadata={
            'description': 'Global observables at their nominal values.'
        }
    )

        NominalNuis : str = field(
        default='nominalNuis',
        metadata={
            'description': 'Nuisance parameters at their nominal values.'
        }
    )

        NominalVars : str = field(
        default='nominalVars',
        metadata={
            'description': 'Variables at their nominal values.'
        }
    )

        NominalPOIs : str = field(
        default='nominalPOIs',
        metadata={
            'description': 'POIs at their nominal values.'
        }
    )

        Weight : str = field(
        default='weight',
        metadata={
            'description': 'Weight variable of a dataset.'
        }
    )

        ConditionalAsimov : str = field(
        default='asimovData_{mu}',
        metadata={
            'description': 'Asimov dataset at conditional POI value of `mu`'
        }
    )

        NominalAsimov : str = field(
        default='asimovData',
        metadata={
            'description': 'Asimov dataset with variables at their nominal values.'
        }
    )

        ChannelAsimov : str = field(
        default='combAsimovData_{label}',
        metadata={
            'description': 'Asimov dataset for a specific channel.'
        }
    )

        NLLSnapshot : str = field(
        default='{nll_name}_{mu}',
        metadata={
            'description': 'Snapshot of NLL named `nll_name` at conditional POI value of `mu`.'
        }
    )

        SidebandLoRange : str = field(
        default='SBLo',
        metadata={
            'description': 'Name of lower side of the sideband.'
        }
    )

        SidebandHiRange : str = field(
        default='SBHi',
        metadata={
            'description': 'Name of higher side of the sideband.'
        }
    )

        BlindRange : str = field(
        default='Blind',
        metadata={
            'description': 'Name of blind range.'
        }
    )
