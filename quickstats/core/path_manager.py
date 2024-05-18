from typing import Optional, Union, List, Dict, Tuple
import os

class DynamicFilePath:
    def __init__(self, basename:str, dirname:Optional[str]=None):
        self.dirname  = dirname
        self.basename = basename
        
    def resolve_basename(self, **parameters):
        return self.basename.format(**parameters)

PathType = Union[str, DynamicFilePath, Tuple[Optional[str], str]]

class PathManager:
    
    @property
    def directories(self):
        return self._directories
    
    @directories.setter
    def directories(self, values:Optional[Dict[str, PathType]]=None):
        self._directories = self._parse_paths(values)
    
    @property
    def files(self):
        return self._files
    
    @files.setter
    def files(self, values:Optional[Dict[str, PathType]]=None):
        self._files = self._parse_paths(values)
    
    def __init__(self, base_path:Optional[str]=None,
                 directories:Optional[Dict[str, PathType]]=None,
                 files:Optional[Dict[str, PathType]]=None):
        self.base_path   = base_path
        self.directories = directories
        self.files       = files
    
    @staticmethod
    def _parse_paths(paths:Optional[Dict[str, PathType]]=None):
        if paths is None:
            return {}
        if not isinstance(paths, dict):
            raise TypeError("paths must be specified in dict format")
        parsed_paths = {}
        for key, value in paths.items():
            if not isinstance(key, str):
                raise TypeError("path name must be a string")
            path = PathManager._parse_path(value)
            parsed_paths[key] = path
        return parsed_paths

    @staticmethod
    def _parse_path(path:PathType):
        if not isinstance(path, (str, tuple, DynamicFilePath)):
            raise TypeError("path must be a tuple/string/DynamicFilePath")
        if isinstance(path, tuple):
            if len(path) != 2:
                raise ValueError("a tuple path format must have a size of two in the form (dirname, basename)")
            return DynamicFilePath(path[1], path[0])
        elif isinstance(path, str):
            return DynamicFilePath(path, None)
        elif isinstance(path, DynamicFilePath):
            return path
        raise TypeError("unknown path format")
        
    def update_directories(self, directories:Optional[Dict[str, PathType]]=None):
        new_directories = self._parse_paths(directories)
        self._directories.update(new_directories)
        
    def update_files(self, files:Optional[Dict[str, PathType]]=None):
        new_files = self._parse_paths(files)
        self._files.update(new_files)
        
    def set_directory(self, directory_name:str, path:PathType, absolute:bool=False):
        if absolute:
            path = os.path.abspath(path)
        self.update_directories({directory_name: self._parse_path(path)})
        
    def set_file(self, file_name:str, file:PathType):
        self.update_files({file_name: self._parse_path(file)})

    def get_base_path(self):
        return self.base_path

    def get_resolved_path(self, path:PathType, subdirectory:Optional[str]=None, **parameters):
        if not isinstance(path, DynamicFilePath):
            path = self._parse_path(path)
        basename = file.resolve_basename(**parameters)
        if subdirectory is not None:
            basename = os.path.join(subdirectory, basename)
        if path.dirname is not None:
            dirname = self.get_directory(path.dirname, **parameters)
        elif self.base_path is not None:
            dirname = self.get_base_path()
        return os.path.join(dirname, basename)
        
    def get_directory(self, dirname:str, check_exist:bool=False, **parameters):
        if dirname not in self.directories:
            raise KeyError(f'unrecognized directory name "{dirname}"')
        directory = self.directories[dirname]
        resolved_directory = self.get_resolved_path(directory, **parameters)
        if check_exist and (not os.path.exists(resolved_directory)):
                raise FileNotFoundError(f'directory "{resolved_directory}" does not exist')
        return resolved_directory
    
    def get_resolved_file(self, filename:str, check_exist:bool=False,
                          subdirectory:Optional[str]=None, **parameters):
        if filename not in self.files:
            raise KeyError(f'unrecognized file name "{filename}"')
        file = self.files[filename]
        resolved_file = self.get_resolved_path(file, subdirectory=subdirectory, **parameters)
        if check_exist and (not os.path.exists(resolved_file)):
                raise FileNotFoundError(f'file "{resolved_file}" does not exist')
        return resolved_file
    
    @staticmethod
    def check_files(files:List[str], file_only:bool=True, check_exist:bool=True):
        if check_exist:
            for file in files:
                if not os.path.exists(file):
                    raise FileNotFoundError(f'file "{file}" does not exist')
        if file_only:
            for file in files:
                if os.path.isdir(file):
                    raise ValueError(f'"{file}" is a directory')
    
    def get_file(self, file_name:str, check_exist:bool=False, **parameters):
        return self.get_resolved_file(file_name, check_exist=check_exist, **parameters)
    
    def get_directories(self, dirnames:Optional[List[str]]=None,
                        check_exist:bool=False, **parameters):
        directories = {}
        if dirnames is None:
            dirnames = list(self.directories.keys())
        for dirname in dirnames:
            dirnames[dirname] = self.get_directory(dirname, check_exist=check_exist, *parameters)
        return dirnames
    
    def get_files(self, filenames:Optional[List[str]]=None,
                  check_exist:bool=False, **parameters):
        files = {}
        if filenames is None:
            filenames = list(self.files.keys())
        for filename in filenames:
            files[filename] = self.get_file(filename, check_exist=check_exist, **parameters)
        return files
    
    def get_relpath(self, path:str):
        if self.base_path is None:
            return path
        return os.path.join(self.base_path, path)
    
    def directory_exists(self, dirname:str, **parameters):
        directory = self.get_directory(dirname, **parameters)
        return os.path.exists(directory)
    
    def file_exists(self, filename:str, **parameters):
        file = self.get_resolved_file(filename, **parameters)
        return os.path.exists(file)
    
    def check_directory(self, dirname:str, **parameters):
        self.get_directory(dirname, check_exist=True, **parameters)
            
    def check_file(self, filename:str, **parameters):
        self.get_resolved_file(filename, check_exist=True, **parameters)
    
    def makedirs(self, include_names:Optional[List[str]]=None,
                 exclude_names:Optional[List[str]]=None,
                 **parameters):
        if include_names is None:
            include_names = list(self.directories.keys())
        if exclude_names is None:
            exclude_names = []
        dirnames = list(set(include_names) - set(exclude_names))
        resolved_dirnames = self.get_directories(dirnames, **parameters)
        from quickstats.utils.common_utils import batch_makedirs
        batch_makedirs(resolved_dirnames)
    
    def makedir_for_files(self, filenames:Union[str, List[str]], **parameters):
        if isinstance(filenames, str):
            filenames = [filenames]
        files = self.get_files(filenames, **parameters)
        resolved_dirnames = []
        for file in files.values():
            dirname = os.path.dirname(file)
            resolved_dirnames.append(dirname)
        from quickstats.utils.common_utils import batch_makedirs
        batch_makedirs(resolved_dirnames)