import os
import click

@click.command(name='process_rfile')
@click.option('-i', '--input_file', 'filename', required=True, 
              help='Input ROOT file to process.')
@click.option('-c', '--config', 'config_path', required=True,
              help='Path to the processor card.')
@click.option('--multithread/--no-multirhread', default=True, show_default=True,
              help='Enable implicit multi-threading.')
@click.option('-g', '--global', 'glob', default=None,
              help='Include global variables in the form "<name>=<value>;..."')
@click.option('-f', '--flag', default=None,
              help='Flags to set (separated by commas).')
@click.option('-v', '--verbosity',  default="INFO", show_default=True,
              help='verbosity level ("DEBUG", "INFO", "WARNING", "ERROR")')
def process_rfile(filename, config_path, multithread, glob, flag, verbosity):
    """
    Process a ROOT file based on RDataFrame routines.
    """
    from quickstats.components.processors import RooProcessor
    from quickstats.utils.string_utils import split_str
    if flag is not None:s
        flags = split_str(flag, sep=',', remove_empty=True)
    else:
        flags = []
    rprocessor = RooProcessor(config_path, multithread=multithread, flags=flags, verbosity=verbosity)
    glob_components = split_str(glob, sep=';', remove_empty=True)
    for component in glob_components:
        tokens = split_str(glob_components, sep='=', remove_empty=True)
        if len(tokens) != 2:
            raise ValueError('invalid global variable format')
        rprocessor.global_variables[tokens[0]] = tokens[1]
    rprocessor.run(filename)