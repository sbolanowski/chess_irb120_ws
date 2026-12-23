MODULE PositionSocketModule

    CONST num PORT2 := 5000;

    VAR socketdev serverSocket;
    VAR socketdev clientSocket;
    VAR string message3;
    VAR robtarget pTCP;

    PROC start_comms()
        SocketCreate serverSocket;
        SocketBind serverSocket, "192.168.125.1", PORT2;
        SocketListen serverSocket;

        WHILE TRUE DO
            SocketAccept serverSocket, clientSocket;

            WHILE TRUE DO
                SocketReceive clientSocket \Str:=message3;

                IF message3 = "POSITION" THEN
                    SendTCPPosition;
                ELSEIF message3 = "END" THEN
                    EXIT;
                ENDIF
            ENDWHILE

            SocketClose clientSocket;
        ENDWHILE
    ENDPROC

    PROC SendTCPPosition()
        pTCP := CRobT(\Tool:=tool0 \WObj:=wobj0);

        ! Response format:
        ! x,y,z,q1,q2,q3,q4;

        SocketSend clientSocket \Str:=NumToStr(pTCP.trans.x, 3);
        SocketSend clientSocket \Str:=",";
        SocketSend clientSocket \Str:=NumToStr(pTCP.trans.y, 3);
        SocketSend clientSocket \Str:=",";
        SocketSend clientSocket \Str:=NumToStr(pTCP.trans.z, 3);
        SocketSend clientSocket \Str:=",";
        SocketSend clientSocket \Str:=NumToStr(pTCP.rot.q1, 3);
        SocketSend clientSocket \Str:=",";
        SocketSend clientSocket \Str:=NumToStr(pTCP.rot.q2, 3);
        SocketSend clientSocket \Str:=",";
        SocketSend clientSocket \Str:=NumToStr(pTCP.rot.q3, 3);
        SocketSend clientSocket \Str:=",";
        SocketSend clientSocket \Str:=NumToStr(pTCP.rot.q4, 3);
        SocketSend clientSocket \Str:=";";
    ENDPROC

ENDMODULE
