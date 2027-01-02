FROM --platform=$BUILDPLATFORM golang:1.26-bookworm AS builder
ARG TARGETOS
ARG TARGETARCH

WORKDIR /src
COPY go.mod go.sum ./
RUN go mod download

COPY . .
RUN GOOS=js GOARCH=wasm go build -ldflags="-s -w" -trimpath -o /out/static/flappy.wasm . && \
    gzip -9 -k /out/static/flappy.wasm && \
    cp "$(go env GOROOT)/lib/wasm/wasm_exec.js" /out/static/ && \
    cp web/index.html /out/static/ && \
    CGO_ENABLED=0 GOOS=${TARGETOS} GOARCH=${TARGETARCH} go build -o /out/flappy-server ./server && \
    CGO_ENABLED=0 GOOS=${TARGETOS} GOARCH=${TARGETARCH} go build -tags bot -o /out/flappy-bot .

FROM debian:bookworm-slim
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY --from=builder /out/flappy-server /app/flappy-server
COPY --from=builder /out/flappy-bot /app/flappy-bot
COPY --from=builder /out/static /app/static
ENV STATIC_DIR=/app/static
ENV PORT=8080
EXPOSE 8080
ENTRYPOINT ["/app/flappy-server"]
