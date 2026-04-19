// Azure infrastructure for the AI Assistant
// Deploy with: az deployment group create --resource-group <rg> --template-file infra/main.bicep

@description('Location for all resources')
param location string = resourceGroup().location

@description('Unique prefix for resource names')
param prefix string = 'cmpy'

// ── Azure OpenAI (already exists — reference only, do not recreate) ───────────
resource openai 'Microsoft.CognitiveServices/accounts@2024-04-01-preview' existing = {
  name: '${prefix}-openai'
}

// ── Azure AI Search ───────────────────────────────────────────────────────────
resource search 'Microsoft.Search/searchServices@2024-03-01-preview' = {
  name: '${prefix}-search'
  location: location
  sku: { name: 'basic' }
  properties: {
    replicaCount: 1
    partitionCount: 1
    publicNetworkAccess: 'Enabled'
  }
}

// ── Storage Account (for raw manuals) ─────────────────────────────────────────
resource storage 'Microsoft.Storage/storageAccounts@2023-05-01' = {
  name: '${prefix}storage'
  location: location
  sku: { name: 'Standard_LRS' }
  kind: 'StorageV2'
}

resource blobService 'Microsoft.Storage/storageAccounts/blobServices@2023-05-01' = {
  parent: storage
  name: 'default'
}

resource manualsContainer 'Microsoft.Storage/storageAccounts/blobServices/containers@2023-05-01' = {
  parent: blobService
  name: 'manuals'
}

// ── Container Apps (for the FastAPI app) ──────────────────────────────────────
resource containerAppsEnv 'Microsoft.App/managedEnvironments@2024-03-01' = {
  name: '${prefix}-env'
  location: location
  properties: {}
}

resource containerApp 'Microsoft.App/containerApps@2024-03-01' = {
  name: '${prefix}-api'
  location: location
  properties: {
    managedEnvironmentId: containerAppsEnv.id
    configuration: {
      ingress: {
        external: true
        targetPort: 8000
      }
      secrets: [
        { name: 'openai-key', value: openai.listKeys().key1 }
        { name: 'search-key', value: search.listAdminKeys().primaryKey }
      ]
    }
    template: {
      containers: [
        {
          name: 'assistant'
          image: 'mcr.microsoft.com/azuredocs/containerapps-helloworld:latest' // replace with your ACR image
          env: [
            { name: 'AZURE_OPENAI_ENDPOINT', value: openai.properties.endpoint }
            { name: 'AZURE_OPENAI_API_KEY', secretRef: 'openai-key' }
            { name: 'AZURE_OPENAI_DEPLOYMENT', value: 'gpt-4o' }
            { name: 'AZURE_OPENAI_EMBEDDING_DEPLOYMENT', value: 'text-embedding-3-large' }
            { name: 'AZURE_SEARCH_ENDPOINT', value: 'https://${search.name}.search.windows.net' }
            { name: 'AZURE_SEARCH_API_KEY', secretRef: 'search-key' }
            { name: 'AZURE_SEARCH_INDEX_NAME', value: 'equipment-manuals' }
          ]
          resources: { cpu: json('0.5'), memory: '1Gi' }
        }
      ]
      scale: { minReplicas: 0, maxReplicas: 3 }
    }
  }
}

// ── Outputs ───────────────────────────────────────────────────────────────────
output openaiEndpoint string = openai.properties.endpoint
output searchEndpoint string = 'https://${search.name}.search.windows.net'
output appUrl string = 'https://${containerApp.properties.configuration.ingress.fqdn}'
