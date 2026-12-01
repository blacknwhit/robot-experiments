"""Redirect only temporary MJCF files after the official simulator module loads."""
import importlib.abc
import importlib.machinery
import sys
from asset_tmp import install

class ObjectLoader(importlib.abc.MetaPathFinder):
    def find_spec(self,fullname,path,target=None):
        if fullname!='robocasa.models.objects.objects':return None
        spec=importlib.machinery.PathFinder.find_spec(fullname,path)
        if spec is None:return None
        delegate=spec.loader
        class Loader:
            def create_module(self,spec):return delegate.create_module(spec)
            def exec_module(self,module):
                delegate.exec_module(module)
                install()
        spec.loader=Loader()
        return spec

sys.meta_path.insert(0,ObjectLoader())
