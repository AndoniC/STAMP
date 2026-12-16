const path = require("path");
const webpack = require("webpack");
const HtmlWebpackPlugin = require("html-webpack-plugin");

module.exports = {
  entry: "./src/index.tsx",
  output: {
    filename: "[name].[contenthash].js",
    path: path.resolve(__dirname, "build"),
    clean: true,
  },
  plugins: [
    new HtmlWebpackPlugin({ template: path.join(__dirname, "public", "index.html") }),
    // API of the machine serving the web (nginx proxies /api to stamp-api). Override with STAMP_API_URL at build.
    new webpack.DefinePlugin({ "process.env.STAMP_API_URL": JSON.stringify(process.env.STAMP_API_URL || "/api") }),
  ],
  devServer: {
    port: 3000,
    historyApiFallback: true,
    // npm start: the API of this machine (python3.12 server/app.py, or the stamp-api container on 5060).
    proxy: [{ context: ["/api"], target: process.env.STAMP_DEV_API || "http://localhost:5060" }],
  },
  module: {
    rules: [
      { test: /\.(ts|tsx)$/, loader: "ts-loader", exclude: /node_modules/ },
      { test: /\.scss$/, use: ["style-loader", "css-loader", "sass-loader"] },
      { test: /\.css$/i, use: ["style-loader", "css-loader"] },
    ],
  },
  resolve: { extensions: [".js", ".ts", ".tsx"] },
  performance: { hints: false },
};
