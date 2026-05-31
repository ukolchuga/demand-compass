/// <reference path="./.sst/platform/config.d.ts" />

/**
 * Demand Compass — SST v4 (Ion) infrastructure.
 *
 * One Python (container) Lambda serves the vanilla SPA and the FastAPI `/api/...`
 * routes behind a Function URL. Decompose runs on AWS Bedrock via the Lambda's
 * IAM role (no API key); the Sybilion / DataForSEO / Apify credentials are set
 * with `sst secret set <Name> <value>` and mapped into the function's
 * environment so the existing pydantic-settings `Settings` reads them verbatim.
 *
 * Deploy: see README "Deploy to AWS (SST)".
 */
export default $config({
  app(input) {
    return {
      name: "demand-compass",
      removal: input?.stage === "production" ? "retain" : "remove",
      home: "aws",
      providers: { aws: { region: "us-east-1" } },
    };
  },
  async run() {
    // Secrets — set with: sst secret set <Name> <value>
    const sybilion = new sst.Secret("SybilionApiKey");
    const dfsAuth = new sst.Secret("DataforseoAuthB64"); // base64("login:password")
    const apify = new sst.Secret("ApifyToken"); // only if DEMAND_SOURCE=google_trends

    const api = new sst.aws.Function("Api", {
      handler: "src/demand_compass/web/lambda_handler.handler",
      runtime: "python3.12",
      python: { container: true }, // heavy deps: numpy, langgraph, boto3, fastapi
      timeout: "900 seconds",
      memory: "3008 MB",
      url: true,
      link: [sybilion, dfsAuth, apify],
      permissions: [{ actions: ["bedrock:InvokeModel"], resources: ["*"] }],
      environment: {
        DECOMPOSE_PROVIDER: "bedrock",
        BEDROCK_MODEL: "anthropic.claude-3-5-sonnet-20241022-v2:0",
        DEMAND_SOURCE: "dataforseo",
        SYBILION_API_KEY: sybilion.value,
        DATAFORSEO_AUTH_B64: dfsAuth.value,
        APIFY_TOKEN: apify.value,
      },
    });

    return { url: api.url };
  },
});
