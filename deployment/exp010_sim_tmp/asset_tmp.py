"""Place RoboCasa's short-lived per-object XML next to links to unchanged source assets."""
from pathlib import Path
from functools import wraps
import inspect,os,tempfile
def install():
    from robocasa.models.objects.objects import MJCFObject
    init=MJCFObject.__init__
    signature=inspect.signature(init)
    @wraps(init)
    def redirected(self,*args,**kwargs):
        bound=signature.bind(self,*args,**kwargs)
        original=Path(bound.arguments['mjcf_path'])
        with tempfile.TemporaryDirectory(prefix='mjcf-',dir=os.environ['TMPDIR']) as td:
            folder=Path(td)
            for child in original.parent.iterdir():
                (folder/child.name).symlink_to(child)
            bound.arguments['mjcf_path']=str(folder/original.name)
            init(*bound.args,**bound.kwargs)
            self.mjcf_path=str(original)
            # Assets are loaded by MuJoCo after this constructor. Resolve each local link now.
            for node in self.root.iter():
                if 'file' in node.attrib:
                    path=Path(node.attrib['file'])
                    if path.is_absolute() and path.is_relative_to(folder):
                        node.set('file',str(path.resolve()))
    MJCFObject.__init__=redirected
