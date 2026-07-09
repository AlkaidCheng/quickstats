import os


class ConfigParser:
    @staticmethod
    def validate_file(filename:str):
        if not os.path.exists(filename):
            raise FileNotFoundError(f"configuration file \"{filename}\" does not exist")

