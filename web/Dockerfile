FROM node:22-slim
WORKDIR /app
COPY package*.json ./
RUN npm ci --omit=dev --omit=optional
COPY . .
ENV NODE_ENV=production
USER node
CMD ["node", "server.js"]
