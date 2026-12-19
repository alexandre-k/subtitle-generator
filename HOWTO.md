# Streaming

Given a movie named `xyz.mp4`, a subtitle file named `xyz.srt`, and a port `8086` accessible through a firewall, to stream we do:
```
flatpak run org.videolan.VLC xyz.mp4 --sub-file=xyz.srt --sout '#transcode{vcodec=h264,vb=2000,soverlay,acodec=mp3,ab=128}:standard{access=http,mux=ts,dst=0.0.0.0:8086/}' --loop
```

And on the receiver-side we open VLC and connect through `http` with: `http://192.168.x.y:8086`.
