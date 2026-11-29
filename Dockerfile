# syntax=docker/dockerfile:1.7
# Production image. tools/build-image.sh builds the service and its native
# libraries in place on the host, stages them, and builds this file on that
# staged context; nothing is compiled here. The base provides glibc,
# libstdc++, libgomp and curl of the same generation as the build host, and the
# NVIDIA container runtime provides the driver (libcuda).
FROM archlinux:base@sha256:375a401bb3c6376b37f40b6dfa25067db37ec78d0b7af67ae6315f43a0184a9d
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility
COPY licenses/ /usr/share/doc/cusco/
COPY lib/ /usr/lib/cusco/
COPY cusco-service /usr/local/bin/cusco-service
# Fail the build, not the deployment, when the base cannot satisfy a library.
RUN echo /usr/lib/cusco > /etc/ld.so.conf.d/cusco.conf \
 && ldconfig \
 && missing="$(ldd /usr/local/bin/cusco-service /usr/lib/cusco/* | grep 'not found' | grep -v 'libcuda\.so\.1' || true)" \
 && if [ -n "$missing" ]; then echo "unresolved libraries:" >&2; echo "$missing" >&2; exit 1; fi
CMD ["/usr/local/bin/cusco-service"]
