import zlib, struct
def read_png(path):
    d=open(path,'rb').read(); pos=8; idat=b''; w=h=None
    while pos<len(d):
        ln=struct.unpack('>I',d[pos:pos+4])[0]; t=d[pos+4:pos+8]; data=d[pos+8:pos+8+ln]
        if t==b'IHDR': w,h=struct.unpack('>II',data[:8])
        elif t==b'IDAT': idat+=data
        elif t==b'IEND': break
        pos+=12+ln
    raw=zlib.decompress(idat); bpp=2; stride=w*bpp; out=[]; prev=bytearray(stride); i=0
    for _ in range(h):
        f=raw[i]; i+=1; line=bytearray(raw[i:i+stride]); i+=stride
        if f==1:
            for k in range(bpp,stride): line[k]=(line[k]+line[k-bpp])&255
        elif f==2:
            for k in range(stride): line[k]=(line[k]+prev[k])&255
        elif f==3:
            for k in range(stride):
                a=line[k-bpp] if k>=bpp else 0
                line[k]=(line[k]+((a+prev[k])>>1))&255
        elif f==4:
            for k in range(stride):
                a=line[k-bpp] if k>=bpp else 0; b=prev[k]; c=prev[k-bpp] if k>=bpp else 0
                p=a+b-c; pa,pb,pc=abs(p-a),abs(p-b),abs(p-c)
                pr=a if (pa<=pb and pa<=pc) else (b if pb<=pc else c)
                line[k]=(line[k]+pr)&255
        out.extend(struct.unpack('>%dH'%w, bytes(line))); prev=line
    return out
