"""Pin the public checkpoint. Treat JS as a data container only."""
import base64, hashlib, json, pathlib, struct
from urllib.request import urlopen
revision = "f62f618b5226995c86f00a8d3c70f2602c9f097a"
digest = "dd11df77382d07a45c7ff7c7c696ed3690dec8fb71f7596b750828523228823d"
url = f"https://raw.githubusercontent.com/xukuih-tech/Kuapao/{revision}/ai/engine/model.js"

def weights(download=False):
    path = pathlib.Path(__file__).parent/"cache"/"model.js"
    if not path.exists() and download:
        data = urlopen(url, timeout=45).read()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError("Model download mismatch")
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(data)
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("Model digest mismatch")
    net = json.loads(data.decode().split('NET = ')[1].split(';')[0])
    raw = base64.b64decode(net['w'], validate=True)
    sizes = [354*256,256,256*128,128,128*128,128,128,1]
    integers = iter(struct.unpack('<%dh' % sum(sizes),raw))
    return [next(integers)*scale for dim,scale in zip(sizes,net['s'],strict=True)
            for _ in range(dim)]

if __name__ == '__main__':
    print(len(weights(True)), 'parameters', digest)
