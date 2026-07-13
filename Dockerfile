FROM astral/uv:python3.10-trixie

RUN echo "alias ll='ls -alF'" >> /root/.bashrc

# Install essential packages
RUN apt-get update && apt-get install -y\
        sudo\
        vim\
        libgl1-mesa-dev\
&& apt-get clean && rm -rf /var/lib/apt/lists/*
