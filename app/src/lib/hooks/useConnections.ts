import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { apiClient } from '@/lib/api/client';
import type {
  CrmConnectionCreate,
  CrmConnectionUpdate,
  PhoneLineCreate,
  PhoneLineUpdate,
} from '@/lib/api/types';
import { agentKeys } from './useVoiceAgents';

const LINES = ['phone-lines'] as const;
const CRMS = ['crm-connections'] as const;

/** `live` keeps polling, for screens that show the connection state. */
export function usePhoneLines(live = false) {
  return useQuery({
    queryKey: LINES,
    queryFn: () => apiClient.listPhoneLines(),
    refetchInterval: live ? 3000 : false,
  });
}

export function usePhoneLineMutations() {
  const qc = useQueryClient();
  const onSuccess = () => qc.invalidateQueries({ queryKey: LINES });
  return {
    save: useMutation({
      mutationFn: ({ id, data }: { id?: string; data: PhoneLineCreate | PhoneLineUpdate }) =>
        id
          ? apiClient.updatePhoneLine(id, data)
          : apiClient.createPhoneLine(data as PhoneLineCreate),
      onSuccess,
    }),
    remove: useMutation({ mutationFn: (id: string) => apiClient.deletePhoneLine(id), onSuccess }),
    reconnect: useMutation({
      mutationFn: (id: string) => apiClient.reconnectPhoneLine(id),
      onSuccess,
    }),
  };
}

export function useCrmConnections(live = false) {
  return useQuery({
    queryKey: CRMS,
    queryFn: () => apiClient.listCrmConnections(),
    refetchInterval: live ? 5000 : false,
  });
}

export function useCrmMutations() {
  const qc = useQueryClient();
  const onSuccess = () => qc.invalidateQueries({ queryKey: CRMS });
  return {
    save: useMutation({
      mutationFn: ({
        id,
        data,
      }: {
        id?: string;
        data: CrmConnectionCreate | CrmConnectionUpdate;
      }) =>
        id
          ? apiClient.updateCrmConnection(id, data)
          : apiClient.createCrmConnection(data as CrmConnectionCreate),
      onSuccess,
    }),
    remove: useMutation({
      mutationFn: (id: string) => apiClient.deleteCrmConnection(id),
      onSuccess,
    }),
    test: useMutation({ mutationFn: (id: string) => apiClient.testCrmConnection(id), onSuccess }),
    retry: useMutation({ mutationFn: (id: string) => apiClient.retryCrmDeliveries(id), onSuccess }),
  };
}

export function useSyncCrmLeads(agentId: string) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: () => apiClient.syncCrmLeads(agentId),
    onSuccess: () => qc.invalidateQueries({ queryKey: agentKeys.detail(agentId) }),
  });
}
