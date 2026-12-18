FROM nvidia/cuda:13.2.0-devel-ubuntu22.04
ENV DEBIAN_FRONTEND=noninteractive

# Use bash shell for conda activation
SHELL ["/bin/bash", "-c"]

RUN apt-get update && apt-get install -y \
    software-properties-common \
    gnupg wget curl git \
    lsb-release ca-certificates \
    sudo time vim
RUN echo "deb [trusted=yes] http://dk.archive.ubuntu.com/ubuntu/ xenial main" |  tee -a /etc/apt/sources.list
RUN echo "deb [trusted=yes] http://dk.archive.ubuntu.com/ubuntu/ xenial universe" |  tee -a /etc/apt/sources.list
RUN rm -rf /var/lib/apt/lists/*
RUN add-apt-repository ppa:ubuntu-toolchain-r/test && \
    apt-get update
RUN apt-get install -y gcc-13 g++-13 llvm-13

# ngAP
RUN apt-get install -y libtbb2-dev
ENV PATH="/opt/conda/bin:${PATH}"
RUN wget https://github.com/Kitware/CMake/releases/download/v3.24.1/cmake-3.24.1-Linux-x86_64.sh \
      -q -O /tmp/cmake-install.sh \
      && chmod u+x /tmp/cmake-install.sh \
      && mkdir /opt/cmake-3.24.1 \
      && /tmp/cmake-install.sh --skip-license --prefix=/opt/cmake-3.24.1 \
      && rm /tmp/cmake-install.sh \
      && ln -s /opt/cmake-3.24.1/bin/* /usr/local/bin

# Hyperscan
RUN apt-get install -y ragel nasm libsqlite3-dev pkg-config libgraphviz-dev
RUN apt-get install -y libz3-dev z3 libicu-dev zlib1g-dev
# RUN apt-get update && apt-get install -y g++-5 gcc-5 

RUN update-alternatives --install /usr/bin/gcc gcc /usr/bin/gcc-13 100 && \
    update-alternatives --install /usr/bin/g++ g++ /usr/bin/g++-13 100

# BitGen
ENV PATH="/opt/conda/bin:${PATH}"
RUN wget -q https://repo.anaconda.com/miniconda/Miniconda3-py310_25.1.1-2-Linux-x86_64.sh \
    && bash Miniconda3-py310_25.1.1-2-Linux-x86_64.sh -b -p /opt/conda \
    && rm Miniconda3-py310_25.1.1-2-Linux-x86_64.sh
RUN conda config --set always_yes yes \
    && conda config --set channel_priority flexible \
    && conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main \
    && conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r

WORKDIR /BitGen

COPY environment.yaml /BitGen/
RUN conda env create -f environment.yaml -y \
    && source /opt/conda/etc/profile.d/conda.sh \
    && conda activate bitgen-py313

RUN /opt/conda/envs/bitgen-py313/bin/uv tool install -p 3.13 serena-agent \
    && /opt/conda/envs/bitgen-py313/bin/uv tool update-shell \
    && /root/.local/bin/serena init

RUN echo "source /opt/conda/etc/profile.d/conda.sh && conda activate bitgen-py313" >> /root/.bashrc
RUN echo "export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6" >> /root/.bashrc

RUN wget https://archives.boost.io/release/1.86.0/source/boost_1_86_0.tar.gz \
    && tar -zxvf boost_1_86_0.tar.gz \
    && cd boost_1_86_0 \
    && ./bootstrap.sh --prefix=/opt/boost-1.86 --with-libraries=system,filesystem,iostreams,regex \
    && ./b2 -j"$(nproc)" variant=release link=shared threading=multi cxxstd=17 \
     --layout=system install \
    && cd ../ \
    && rm boost_1_86_0.tar.gz

CMD ["bash", "--login"]

ENV PYTHONUNBUFFERED=1

ENV BITGEN_ROOT=/workspaces/BitGen
ENV PATH=${BITGEN_ROOT}/parabix-devel/build/bin:${PATH}
ENV PATH=${BITGEN_ROOT}/hscompile/build:${PATH}
ENV PATH=${BITGEN_ROOT}/ngAP/code/build/bin:${PATH}
ENV PATH=${BITGEN_ROOT}/VASim:${PATH}
ENV PATH=/root/.local/bin:${PATH}
ENV CUDA_HOME=/usr/local/cuda
