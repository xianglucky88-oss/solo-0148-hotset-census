ARG BASE_IMAGE=python:3.11.2-slim-bullseye
FROM ${BASE_IMAGE}
WORKDIR /opt/hotsetcensus
COPY hotsetcensus hotsetcensus
COPY examples examples
RUN python3 -c 'import sys; assert sys.version_info[:3] == (3, 11, 2)' && python3 -m compileall -q hotsetcensus examples
CMD ["python3", "-B", "-m", "examples.shifting_rows"]
